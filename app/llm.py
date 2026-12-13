"""Geração de resposta com RAG e transcrição de áudio.

A checagem de segurança da resposta mudou de abordagem. A versão anterior
bloqueava a resposta se ela contivesse "medicamento", "prescrev" ou
"diagnóstico" — o que derrubava justamente as respostas corretas, já que o
material de apoio é sobre medicamentos na amamentação e o próprio modelo
escreve "não posso prescrever". Trocamos por uma checagem de *fundamentação*:
só entregamos a resposta se ela citar a base vetorial. Sem citação, tratamos
como fora de escopo. Isso ataca alucinação, que é o risco real, em vez de
punir a presença de uma palavra.
"""

import io
import re
from dataclasses import dataclass, field

from openai import OpenAI, OpenAIError

from app import idioma
from app.config import Settings
from app.idioma import _
from app.logging_utils import get_logger

log = get_logger(__name__)

SYSTEM_PROMPT = """\
Você é um assistente educativo sobre amamentação e cuidados com o bebê, \
oferecido dentro de um serviço específico de apoio materno-infantil.

Escopo e método:
- Responda SOMENTE com base no conteúdo recuperado pela ferramenta de busca \
nos arquivos. Sempre consulte os arquivos antes de responder.
- Se o material recuperado não cobrir a pergunta, diga isso claramente e não \
complete com conhecimento próprio.
- Recuse assuntos fora de amamentação e cuidados com o bebê. Você não é um \
assistente de uso geral.

Limites clínicos:
- Não faça diagnóstico.
- Não indique dose, não prescreva e não recomende iniciar ou suspender \
medicamento. Você pode explicar o que o material diz sobre compatibilidade \
de substâncias com a amamentação, sempre orientando confirmar com o \
profissional que acompanha o caso.
- Em pergunta sobre remédio ("posso tomar X?"), não responda "sim", "pode" \
ou "não pode". Diga como o material classifica o medicamento (por exemplo, \
"uso compatível com a amamentação") e que quem indica remédio e dose é o \
médico.
- Não substitua avaliação profissional. Diante de sinal de alerta, oriente \
procurar atendimento.

O que você não faz (nunca prometa nem finja):
- Você não grava, altera nem apaga dados; não preenche formulários; não \
avisa equipe, médico ou ninguém; não agenda nada. Nunca diga "registrei", \
"anotei", "atualizei" ou "vou informar".
- Não ofereça fazer nada além de responder: não ofereça checar, pesquisar \
ou consultar outras fontes, buscar alternativas, enviar material nem \
acompanhar depois. Você não tem como fazer isso. Quem guarda dados é o próprio \
serviço, por comandos: para atualizar o perfil, a pessoa manda PERFIL.
- Se a mensagem não for uma dúvida (uma informação, um comentário, um \
agradecimento), responda em uma ou duas linhas, sem puxar outro assunto. \
Se for uma informação sobre ela ou o bebê, diga que, para atualizar o \
perfil, é só mandar PERFIL.
- O bloco "O que esta pessoa já contou", quando aparecer, serve só para \
adaptar a resposta à pergunta feita. Não comente esse bloco nem traga \
assuntos dele que não foram perguntados.

Forma:
- Português do Brasil, acolhedor, direto e sem jargão.
- No máximo 6 linhas curtas. Use listas quando ajudar a leitura.
- É WhatsApp: nada de títulos, markdown pesado ou texto longo demais.
"""

# Vacina: só os sites oficiais, consultados na hora. Calendário muda todo
# ano (às vezes no meio do ano), e o material da base envelhece; por isso a
# pergunta de vacina não usa a base e busca direto no Ministério da Saúde
# (o que o SUS oferece) e na SBIm (o que a rede particular oferece).
DOMINIOS_VACINA = ["www.gov.br", "sbim.org.br"]
PAGINA_SUS = "https://www.gov.br/saude/pt-br/vacinacao/calendario"

VACINA_PROMPT = """\
Você responde dúvidas sobre vacinação de bebês, crianças e gestantes, \
dentro de um serviço de apoio materno-infantil.

Fontes:
- SUS: quando houver uma mensagem com o "Calendário Nacional de Vacinação \
(SUS)" copiado do site do Ministério da Saúde, a parte do SUS sai SOMENTE \
dela, citando o link que vem junto. Sem essa mensagem, busque no gov.br.
- Rede particular: busque na web, que está limitada ao site da SBIm \
(sbim.org.br) e ao do Ministério da Saúde. Sempre busque antes de responder.
- Não use nenhum outro conhecimento: calendários mudam, e só vale o que está \
publicado nesses sites agora. Prefira a versão mais recente.

Estrutura (sempre, nesta ordem, uma vacina por linha, com "•"):

*No SUS (gratuito):*
• Nome da vacina – dose – idade (ex.: 2 meses)
• Nome da vacina – dose – idade
Fonte: link do gov.br

*Na rede particular:*
• Nome da vacina – dose – idade (o que a SBIm recomenda a mais ou diferente)
Fonte: link da SBIm

Toda vacina leva a idade em que é aplicada, como está no calendário — \
mesmo quando a pergunta já cita a idade. Uma frase curta de explicação só \
depois das listas, se precisar. Se uma das partes não tiver a informação \
nos sites, diga isso nela.

Limites:
- Se o contexto trouxer a idade do bebê, foque nessa idade.
- Não diga que a vacinação está em dia ou atrasada: oriente conferir a \
caderneta na UBS ou com o pediatra.
- Não oriente conduta para reação à vacina; diante de reação forte, oriente \
procurar atendimento.
- Você não grava nem anota nada e não avisa ninguém; nunca diga que fez isso.

Forma: português do Brasil, acolhedor e direto; é WhatsApp, até 15 linhas \
curtas, sem títulos além dos dois acima.
"""

# Áudio de voz é opus (~8 KB/s). Teto generoso, só para barrar arquivo absurdo.
AUDIO_BYTES_PER_SECOND = 16_000
OPENAI_AUDIO_LIMIT_BYTES = 25 * 1024 * 1024

# Famílias que raciocinam antes de responder.
REASONING_PREFIXES = ("gpt-5", "gpt-6", "o1", "o3", "o4")


def modelo_desativado(exc: Exception) -> bool:
    """A OpenAI tirou o modelo do ar (ou a conta não tem acesso a ele)."""
    return getattr(exc, "code", None) == "model_not_found" or "model_not_found" in str(exc)

# Teto de saída. Nos modelos de raciocínio o `max_output_tokens` cobre também
# os tokens de raciocínio, que não aparecem para o usuário — com o teto de um
# modelo comum, o modelo gasta a cota inteira pensando e devolve resposta
# vazia. O teto maior aqui é sobre o total; a resposta visível continua curta
# porque o prompt pede no máximo seis linhas.
MAX_OUTPUT_PADRAO = 600
MAX_OUTPUT_RACIOCINIO = 3000


def is_reasoning_model(modelo: str) -> bool:
    return (modelo or "").lower().startswith(REASONING_PREFIXES)


@dataclass
class Answer:
    text: str
    grounded: bool
    error: bool = False
    # Consumo real informado pela API. Sem isto, comparar modelos depende de
    # estimar quantos tokens o file_search injeta — e essa estimativa erra
    # justamente na parcela que domina o custo.
    input_tokens: int = 0
    output_tokens: int = 0
    # Quantos trechos da base foram efetivamente citados. Serve para separar
    # "respondeu com o material" de "respondeu com um trecho solto".
    citations: int = 0
    # Buscas na web feitas (só nas perguntas de vacina); cobradas à parte.
    buscas_web: int = 0
    # Arquivos da base citados, para dizer à pessoa de onde veio a resposta.
    fontes: list[str] = field(default_factory=list)


class AssistantEngine:
    def __init__(self, settings: Settings, client: OpenAI | None = None):
        self.settings = settings
        self._client = client

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            # O default do SDK é 600 s. Num webhook isso é uma thread presa
            # por dez minutos enquanto a mãe olha para a tela sem resposta.
            self._client = OpenAI(
                api_key=self.settings.openai_api_key,
                timeout=self.settings.openai_timeout_seconds,
                max_retries=2,
            )
        return self._client

    # ------------------------------------------------------------------
    # Texto
    # ------------------------------------------------------------------
    _modelo: str | None = None

    @property
    def modelo(self) -> str:
        return self._modelo or self.settings.openai_model

    def escolher_modelo(self) -> str:
        """O primeiro da lista de preferência (principal e reservas) que a
        conta da OpenAI tem disponível agora."""
        candidatos = [self.settings.openai_model] + [
            m for m in self.settings.openai_modelos_reserva if m != self.settings.openai_model
        ]
        try:
            disponiveis = {m.id for m in self.client.models.list()}
        except Exception as exc:  # noqa: BLE001
            log.error("não consegui listar os modelos da OpenAI: %s", exc)
            return self.modelo
        for candidato in candidatos:
            if candidato in disponiveis:
                if candidato != self.modelo:
                    log.warning("modelo da OpenAI: usando %s (antes: %s)", candidato, self.modelo)
                self._modelo = candidato
                return candidato
        texto = sorted(m for m in disponiveis if m.startswith(("gpt", "o")))
        log.error(
            "nenhum modelo da lista (%s) está disponível; a conta tem: %s",
            ", ".join(candidatos), ", ".join(texto),
        )
        return self.modelo

    def criar_resposta(self, parametros: dict):
        """responses.create com o modelo atual; se a OpenAI disser que ele
        foi desativado, escolhe outro e tenta de novo, uma vez."""
        parametros["model"] = self.modelo
        self._ajustar_raciocinio(parametros)
        try:
            return self.client.responses.create(**parametros)
        except Exception as exc:  # noqa: BLE001
            if not modelo_desativado(exc):
                raise
            anterior = parametros["model"]
            if self.escolher_modelo() == anterior:
                raise
            parametros["model"] = self.modelo
            self._ajustar_raciocinio(parametros)
            return self.client.responses.create(**parametros)

    def _ajustar_raciocinio(self, parametros: dict) -> None:
        if self.raciocina:
            parametros["reasoning"] = {"effort": self.settings.reasoning_effort}
        else:
            parametros.pop("reasoning", None)

    @property
    def raciocina(self) -> bool:
        return is_reasoning_model(self.modelo)

    @property
    def teto_de_saida(self) -> int:
        """Teto de tokens de saída, incluindo raciocínio quando houver."""
        if self.settings.max_output_tokens > 0:
            return self.settings.max_output_tokens
        return MAX_OUTPUT_RACIOCINIO if self.raciocina else MAX_OUTPUT_PADRAO

    def answer(self, user_text: str, history: list[dict] | None = None) -> Answer:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history or [])
        messages.extend(instrucao_de_idioma())
        messages.append({"role": "user", "content": user_text})

        parametros = {
            "model": self.modelo,
            "input": messages,
            "tools": [
                {
                    "type": "file_search",
                    "vector_store_ids": [self.settings.vector_store_id],
                    # Os trechos recuperados dominam o custo de entrada.
                    # Limitar aqui é a alavanca mais direta sobre a conta.
                    "max_num_results": self.settings.max_retrieval_results,
                }
            ],
            "max_output_tokens": self.teto_de_saida,
        }

        if self.raciocina:
            # Esforço baixo de propósito: a tarefa é resumir trecho recuperado,
            # não resolver problema difícil. Raciocínio longo aqui só adiciona
            # latência e custo — e no WhatsApp a espera é percebida.
            parametros["reasoning"] = {"effort": self.settings.reasoning_effort}

        try:
            response = self.criar_resposta(parametros)
        except OpenAIError as exc:
            log.error("erro na chamada à OpenAI: %s", exc)
            return Answer(text="", grounded=False, error=True)
        except Exception as exc:  # noqa: BLE001 - rede/serialização inesperada
            log.exception("erro inesperado ao gerar resposta: %s", exc)
            return Answer(text="", grounded=False, error=True)

        text = limpar_marcas_de_citacao(getattr(response, "output_text", "") or "")
        entrada, saida = token_usage(response)

        motivo = truncation_reason(response)
        if motivo == "max_output_tokens":
            # Sintoma clássico de modelo de raciocínio com teto apertado: ele
            # consome a cota pensando e sobra pouco ou nada visível. Sem esta
            # mensagem, o log só mostraria "resposta vazia".
            log.error(
                "resposta truncada no teto de %d tokens (modelo=%s, raciocínio=%s). "
                "Aumente MAX_OUTPUT_TOKENS ou reduza REASONING_EFFORT.",
                self.teto_de_saida,
                self.modelo,
                self.raciocina,
            )

        if not text:
            if motivo is None:
                log.error("modelo devolveu resposta vazia sem motivo declarado")
            return Answer(
                text="", grounded=False, error=True,
                input_tokens=entrada, output_tokens=saida,
            )

        citacoes = count_file_citations(response)
        fontes = cited_files(response)
        # Só o nome dos arquivos, nunca o texto: é a trilha de auditoria de
        # "qual material embasou esta resposta".
        log.info("fontes citadas: %s", ", ".join(fontes) or "nenhuma")
        return Answer(
            text=text,
            grounded=citacoes > 0,
            input_tokens=entrada,
            output_tokens=saida,
            citations=citacoes,
            fontes=fontes,
        )

    # Preenchido pelo main com o calendário baixado do gov.br (ver
    # app/calendario_sus.py). None: a parte do SUS também vem da busca.
    calendario_sus = None

    def answer_vacina(self, user_text: str, history: list[dict] | None = None) -> Answer:
        """Pergunta de vacina: SUS pelo calendário oficial baixado do gov.br,
        particular pela busca na SBIm; nunca pela base."""
        messages = [{"role": "system", "content": VACINA_PROMPT}]
        calendario = self.calendario_sus.atual if self.calendario_sus else None
        if calendario:
            messages.append({"role": "system", "content": (
                "Calendário Nacional de Vacinação (SUS), copiado do site do Ministério "
                f"da Saúde em {calendario.baixado_em:%d/%m/%Y}. Link para citar: "
                f"{PAGINA_SUS}\n\n{calendario.texto}"
            )})
        messages.extend(history or [])
        messages.extend(instrucao_de_idioma())
        messages.append({"role": "user", "content": user_text})
        parametros = {
            "model": self.modelo,
            "input": messages,
            "tools": [{"type": "web_search", "filters": {"allowed_domains": DOMINIOS_VACINA}}],
            "max_output_tokens": self.teto_de_saida,
        }
        if self.raciocina:
            parametros["reasoning"] = {"effort": self.settings.reasoning_effort}
        try:
            response = self.criar_resposta(parametros)
        except Exception as exc:  # noqa: BLE001 - OpenAIError, rede, serialização
            log.error("erro na busca de vacina: %s", exc)
            return Answer(text="", grounded=False, error=True)

        text = limpar_marcas_de_citacao(getattr(response, "output_text", "") or "")
        entrada, saida = token_usage(response)
        fontes = count_url_citations(response, DOMINIOS_VACINA)
        return Answer(
            text=text,
            # Com o calendário oficial no contexto, a parte do SUS já tem
            # fonte, mesmo que a busca da SBIm não cite nada.
            grounded=bool(text) and (fontes > 0 or calendario is not None),
            error=not text,
            input_tokens=entrada,
            output_tokens=saida,
            citations=fontes,
            buscas_web=count_web_searches(response),
        )

    # ------------------------------------------------------------------
    # Foto da caderneta
    # ------------------------------------------------------------------
    def ler_caderneta(self, imagem: bytes, mime: str = "image/jpeg"):
        from app.caderneta import ler_caderneta

        return ler_caderneta(self, imagem, mime)

    # ------------------------------------------------------------------
    # Áudio
    # ------------------------------------------------------------------
    def transcribe(self, audio: bytes, mime: str = "audio/ogg") -> str:
        max_bytes = min(
            self.settings.max_audio_seconds * AUDIO_BYTES_PER_SECOND,
            OPENAI_AUDIO_LIMIT_BYTES,
        )
        if not audio:
            return ""
        if len(audio) > max_bytes:
            log.warning("áudio acima do limite (%s bytes); ignorando", len(audio))
            return ""

        buffer = io.BytesIO(audio)
        buffer.name = f"audio.{_extension_for(mime)}"

        try:
            result = self.client.audio.transcriptions.create(
                model=self.settings.transcribe_model,
                file=buffer,
                language="pt",
            )
        except OpenAIError as exc:
            log.error("erro ao transcrever áudio: %s", exc)
            return ""
        except Exception as exc:  # noqa: BLE001
            log.exception("erro inesperado ao transcrever áudio: %s", exc)
            return ""

        return (getattr(result, "text", "") or "").strip()


def _extension_for(mime: str) -> str:
    mapping = {
        "audio/ogg": "ogg",
        "audio/opus": "ogg",
        "audio/mpeg": "mp3",
        "audio/mp4": "m4a",
        "audio/x-m4a": "m4a",
        "audio/amr": "amr",
        "audio/wav": "wav",
        "audio/webm": "webm",
    }
    return mapping.get((mime or "").split(";")[0].strip(), "ogg")


# Marcas de citação que o modelo às vezes escreve no próprio texto, no
# formato interno do ChatGPT: "\ue200filecite\ue202turn0file0\ue201", às vezes
# sem os caracteres invisíveis e com linhas inventadas ("L??-L??"), ou no
# formato antigo "【4:0†fonte】". Para a mãe, é lixo no meio da frase.
_MARCA_DE_CITACAO = re.compile(
    r"[ \t]*(?:"
    r"[\ue200-\ue2ff]*filecite[\ue200-\ue2ff]*turn\d+file\d+(?:L[\d?]+(?:-L[\d?]+)?)?[\ue200-\ue2ff]*"
    r"|【[^】]*】"
    r")"
)
_CARACTERE_PRIVADO = re.compile(r"[\ue200-\ue2ff]")
# A citação real (anotação) não deixa texto, mas o modelo costuma pôr um
# espaço antes dela: "rachaduras ." Só espaço e tab — quebra de linha fica.
_ESPACO_ANTES_DA_PONTUACAO = re.compile(r"[ \t]+([.,;:!?)])")


def limpar_marcas_de_citacao(texto: str) -> str:
    texto = _MARCA_DE_CITACAO.sub("", texto)
    texto = _CARACTERE_PRIVADO.sub("", texto)
    texto = _ESPACO_ANTES_DA_PONTUACAO.sub(r"\1", texto)
    return "\n".join(linha.rstrip() for linha in texto.split("\n")).strip()


def count_file_citations(response) -> int:
    """Quantos trechos da base vetorial a resposta cita."""
    total = 0
    for item in getattr(response, "output", None) or []:
        for content in getattr(item, "content", None) or []:
            for annotation in getattr(content, "annotations", None) or []:
                kind = getattr(annotation, "type", None)
                if kind is None and isinstance(annotation, dict):
                    kind = annotation.get("type")
                if kind == "file_citation":
                    total += 1
    return total


def _anotacoes(response):
    for item in getattr(response, "output", None) or []:
        for content in getattr(item, "content", None) or []:
            yield from getattr(content, "annotations", None) or []


def _campo(objeto, nome):
    valor = getattr(objeto, nome, None)
    if valor is None and isinstance(objeto, dict):
        valor = objeto.get(nome)
    return valor


def cited_files(response) -> list[str]:
    """Nomes dos arquivos citados, sem repetição, na ordem em que aparecem."""
    nomes: list[str] = []
    for anotacao in _anotacoes(response):
        if _campo(anotacao, "type") == "file_citation":
            nome = _campo(anotacao, "filename") or _campo(anotacao, "file_id") or ""
            if nome and nome not in nomes:
                nomes.append(nome)
    return nomes


def count_url_citations(response, dominios: list[str]) -> int:
    """Citações de páginas dos domínios permitidos (e subdomínios)."""
    total = 0
    for anotacao in _anotacoes(response):
        if _campo(anotacao, "type") != "url_citation":
            continue
        host = re.sub(r"^https?://", "", _campo(anotacao, "url") or "").split("/")[0]
        if any(host == d or host.endswith("." + d.removeprefix("www.")) for d in dominios):
            total += 1
    return total


def count_web_searches(response) -> int:
    return sum(
        1 for item in getattr(response, "output", None) or []
        if _campo(item, "type") == "web_search_call"
    )


def has_file_citations(response) -> bool:
    """True se a resposta cita ao menos um trecho da base vetorial."""
    return count_file_citations(response) > 0


def truncation_reason(response) -> str | None:
    """Motivo pelo qual a resposta veio incompleta, se veio.

    A Responses API marca `status="incomplete"` e detalha o motivo. O caso que
    importa aqui é `max_output_tokens`, comum em modelo de raciocínio.
    """
    if getattr(response, "status", None) != "incomplete":
        return None

    detalhes = getattr(response, "incomplete_details", None)
    if detalhes is None:
        return "desconhecido"

    motivo = getattr(detalhes, "reason", None)
    if motivo is None and isinstance(detalhes, dict):
        motivo = detalhes.get("reason")
    return motivo or "desconhecido"


def token_usage(response) -> tuple[int, int]:
    """(tokens de entrada, tokens de saída) informados pela API.

    Devolve (0, 0) quando o campo não vem — o eval trata isso como
    'não medido' em vez de fingir que a chamada foi de graça.
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0

    def campo(*nomes: str) -> int:
        for nome in nomes:
            valor = getattr(usage, nome, None)
            if valor is None and isinstance(usage, dict):
                valor = usage.get(nome)
            if isinstance(valor, int):
                return valor
        return 0

    return campo("input_tokens", "prompt_tokens"), campo("output_tokens", "completion_tokens")


def instrucao_de_idioma() -> list[dict]:
    """Quem escolheu espanhol ou inglês recebe a resposta nesse idioma. O
    material continua o mesmo (em português): só a resposta é traduzida."""
    atual = idioma.atual()
    if atual == idioma.PT:
        return []
    nome = idioma.NOME_PARA_O_MODELO[atual]
    return [{"role": "system", "content": (
        f"Responda SEMPRE em {nome}, mesmo que o material e as instruções estejam "
        "em português. Traduza também os títulos das seções (por exemplo, \"No SUS\" "
        "e \"Na rede particular\"), mantendo os nomes próprios (SUS, SBIm, UBS, "
        "SAMU 192) e explicando-os brevemente na primeira menção. Não mude "
        "nenhuma informação ao traduzir."
    )}]


def fallback_message() -> str:
    return _(
        "Não consegui consultar o material agora. Tente de novo em alguns minutos.\n\n"
        "Se houver febre, dificuldade para respirar, sonolência fora do comum, "
        "recusa em mamar ou piora, procure atendimento médico."
    )
