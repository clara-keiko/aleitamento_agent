"""Configuração via variáveis de ambiente.

A aplicação nunca quebra no import por falta de variável: ela sobe, expõe
/health informando o que falta e recusa o processamento de mensagens. Isso
evita o ciclo "deploy falha e não dá para ler o log" em plataformas como
Render, e mantém o healthcheck respondendo durante uma rotação de segredo.
"""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

# Provedores de canal suportados.
PROVIDER_META = "meta"
PROVIDER_TWILIO = "twilio"
# Conexão não oficial (WhatsApp Web). Ver app/channels/evolution.py.
PROVIDER_EVOLUTION = "evolution"


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = _env(name).replace(",", ".")
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on", "sim"}


@dataclass
class Settings:
    # Canal
    provider: str = field(default_factory=lambda: _env("WHATSAPP_PROVIDER", PROVIDER_META).lower())

    # Meta Cloud API
    verify_token: str = field(default_factory=lambda: _env("VERIFY_TOKEN"))
    whatsapp_token: str = field(default_factory=lambda: _env("WHATSAPP_TOKEN"))
    phone_number_id: str = field(default_factory=lambda: _env("PHONE_NUMBER_ID"))
    app_secret: str = field(default_factory=lambda: _env("APP_SECRET"))
    graph_version: str = field(default_factory=lambda: _env("GRAPH_VERSION", "v25.0"))

    # Twilio (caminho alternativo de número, ver docs/OPERACAO.md)
    twilio_account_sid: str = field(default_factory=lambda: _env("TWILIO_ACCOUNT_SID"))
    twilio_auth_token: str = field(default_factory=lambda: _env("TWILIO_AUTH_TOKEN"))
    twilio_whatsapp_from: str = field(default_factory=lambda: _env("TWILIO_WHATSAPP_FROM"))
    public_base_url: str = field(default_factory=lambda: _env("PUBLIC_BASE_URL"))

    # Evolution API (conexão não oficial — ver app/channels/evolution.py)
    evolution_base_url: str = field(default_factory=lambda: _env("EVOLUTION_BASE_URL"))
    evolution_api_key: str = field(default_factory=lambda: _env("EVOLUTION_API_KEY"))
    evolution_instance: str = field(default_factory=lambda: _env("EVOLUTION_INSTANCE"))
    # Pausa entre balões da mesma resposta. Rajada no mesmo segundo é padrão
    # de robô, e é o que os detectores procuram.
    evolution_send_delay_ms: int = field(
        default_factory=lambda: _env_int("EVOLUTION_SEND_DELAY_MS", 1200)
    )

    # Memória persistente (ver docs/MEMORIA_E_LEMBRETES.md). Só liga com as
    # três: banco, chave de cifra e a chave geral. MEMORIA_ATIVA fica falsa
    # até a política de privacidade nova estar publicada.
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL"))
    chave_dados: str = field(default_factory=lambda: _env("CHAVE_DADOS"))
    memoria_ativa: bool = field(default_factory=lambda: _env_bool("MEMORIA_ATIVA", False))
    # Link da política de privacidade, mostrado na pergunta de consentimento.
    url_politica: str = field(
        default_factory=lambda: _env(
            "URL_POLITICA", "https://aleitamento-agent-cmb6.onrender.com/privacidade"
        )
    )
    # Página pública de planos, pagamento, cancelamento e reembolso.
    url_planos: str = field(
        default_factory=lambda: _env(
            "URL_PLANOS", "https://aleitamento-agent-cmb6.onrender.com/planos"
        )
    )
    # Sem mensagem por este tempo, a conta fica inativa; inativa por este
    # outro, é apagada. Pedido de exclusão apaga na hora.
    retencao_meses_sem_uso: int = field(
        default_factory=lambda: _env_int("RETENCAO_MESES_SEM_USO", 12)
    )
    retencao_meses_inativa: int = field(
        default_factory=lambda: _env_int("RETENCAO_MESES_INATIVA", 24)
    )

    # De quanto em quanto tempo conferir se o número caiu e religar. 0 desliga.
    vigia_intervalo_s: int = field(default_factory=lambda: _env_int("VIGIA_INTERVALO_S", 120))

    # "Digitando..." antes de cada balão, proporcional ao tamanho do texto,
    # até este teto. Resposta instantânea, sem digitação, é assinatura de robô.
    # 0 desliga.
    evolution_digitando_max_ms: int = field(
        default_factory=lambda: _env_int("EVOLUTION_DIGITANDO_MAX_MS", 6000)
    )
    # Pausa entre as pessoas liberadas à mão pelo painel, para não virar rajada.
    pausa_entre_liberacoes_s: int = field(
        default_factory=lambda: _env_int("PAUSA_ENTRE_LIBERACOES_S", 20)
    )

    # OpenAI
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    vector_store_id: str = field(default_factory=lambda: _env("VECTOR_STORE_ID"))
    openai_model: str = field(default_factory=lambda: _env("OPENAI_MODEL", "gpt-5.4-mini"))
    # Conferir na subida se o modelo ainda existe na OpenAI (desligado nos testes).
    checar_modelo_na_subida: bool = field(
        default_factory=lambda: _env_bool("CHECAR_MODELO_NA_SUBIDA", True)
    )
    # Reservas, em ordem de preferência: se o modelo principal for desativado
    # pela OpenAI (gpt-5-mini saiu em 11/12/2026), o serviço passa sozinho
    # para o primeiro destes que a conta tiver.
    openai_modelos_reserva: list[str] = field(default_factory=lambda: [
        m.strip() for m in _env(
            "OPENAI_MODELOS_RESERVA",
            "gpt-5.4-mini,gpt-5.6-terra,gpt-6.1-terra,gpt-5.4,gpt-4.1-mini",
        ).split(",") if m.strip()
    ])
    # Só se aplica a modelo de raciocínio. "low" porque a tarefa é resumir
    # trecho recuperado, não resolver problema difícil: esforço alto aqui
    # só adiciona latência e tokens.
    reasoning_effort: str = field(default_factory=lambda: _env("REASONING_EFFORT", "low"))
    transcribe_model: str = field(
        default_factory=lambda: _env("TRANSCRIBE_MODEL", "gpt-4o-mini-transcribe")
    )
    # Segundos até desistir de uma chamada. O default do SDK é 600 s, o que
    # num webhook é uma thread presa por dez minutos.
    openai_timeout_seconds: int = field(
        default_factory=lambda: _env_int("OPENAI_TIMEOUT_SECONDS", 45)
    )
    # Trechos recuperados por pergunta: principal alavanca de custo e latência.
    max_retrieval_results: int = field(
        default_factory=lambda: _env_int("MAX_RETRIEVAL_RESULTS", 8)
    )
    # 0 = decidir pelo modelo. Modelo de raciocínio precisa de teto bem maior,
    # porque os tokens de raciocínio entram nessa mesma conta.
    max_output_tokens: int = field(default_factory=lambda: _env_int("MAX_OUTPUT_TOKENS", 0))

    # Protótipo web. Serve a mesma lógica do WhatsApp no navegador, para
    # validar conteúdo antes de existir número.
    enable_web: bool = field(default_factory=lambda: _env_bool("ENABLE_WEB", True))
    # Sem código, uma URL pública deixa qualquer um gastar sua cota da OpenAI.
    web_access_code: str = field(default_factory=lambda: _env("WEB_ACCESS_CODE"))

    # Comportamento
    enable_audio: bool = field(default_factory=lambda: _env_bool("ENABLE_AUDIO", True))
    # Turnos (usuário + assistente) mantidos como contexto curto por telefone.
    history_turns: int = field(default_factory=lambda: _env_int("HISTORY_TURNS", 6))
    history_ttl_seconds: int = field(default_factory=lambda: _env_int("HISTORY_TTL_SECONDS", 1800))
    # Teto simples de mensagens por telefone por janela, para conter abuso e custo.
    rate_limit_messages: int = field(default_factory=lambda: _env_int("RATE_LIMIT_MESSAGES", 20))
    rate_limit_window_seconds: int = field(
        default_factory=lambda: _env_int("RATE_LIMIT_WINDOW_SECONDS", 600)
    )
    max_audio_seconds: int = field(default_factory=lambda: _env_int("MAX_AUDIO_SECONDS", 120))
    # Se preenchida (números separados por vírgula), o agente só responde a
    # estes remetentes e ignora os outros em silêncio. Vazia = todos. Existe
    # para testar num número que também recebe conversas de verdade, e para
    # piloto fechado. Não se aplica ao protótipo web.
    allowed_senders: str = field(default_factory=lambda: _env("ALLOWED_SENDERS"))

    # Fase de testes (ver app/piloto.py e docs/PILOTO.md).
    # "convite": só quem entrou por um código de convite conversa.
    # "aberto": qualquer um. Não se aplica ao protótipo web.
    modo_acesso: str = field(default_factory=lambda: _env("MODO_ACESSO", "aberto").lower())
    # "CODIGO:VAGAS" separados por vírgula. Ex.: "MAMAE2026:30".
    convites: str = field(default_factory=lambda: _env("CONVITES"))
    # Perguntas que chamam o modelo, por pessoa, por dia. 0 = sem limite.
    limite_diario_por_pessoa: int = field(
        default_factory=lambda: _env_int("LIMITE_DIARIO_POR_PESSOA", 0)
    )
    # Teto de gasto com o modelo no mês, em dólares. 0 = sem teto.
    orcamento_mensal_usd: float = field(
        default_factory=lambda: _env_float("ORCAMENTO_MENSAL_USD", 0.0)
    )
    # Preço do modelo por 1 milhão de tokens, para converter o consumo real
    # em dólares. Padrão: gpt-5-mini. ⚠️ Confira em platform.openai.com/pricing
    # se trocar de modelo ou se a tabela mudar.
    preco_entrada_usd_1m: float = field(
        default_factory=lambda: _env_float("PRECO_ENTRADA_USD_1M", 0.25)
    )
    preco_saida_usd_1m: float = field(
        default_factory=lambda: _env_float("PRECO_SAIDA_USD_1M", 2.00)
    )
    # A OpenAI cobra cada busca na base à parte dos tokens (file_search:
    # US$ 2,50 por mil chamadas). Sem isto, o gasto apurado sairia pela metade.
    custo_busca_usd: float = field(
        default_factory=lambda: _env_float("CUSTO_BUSCA_USD", 0.0025)
    )
    # Baixar o calendário do SUS do gov.br (ver app/calendario_sus.py).
    calendario_sus_ativo: bool = field(
        default_factory=lambda: _env_bool("CALENDARIO_SUS_ATIVO", True)
    )
    # Planos e limites por pessoa (ver app/planos.py). Desligado: vale o
    # limite diário do piloto, igual para todos.
    planos_ativos: bool = field(default_factory=lambda: _env_bool("PLANOS_ATIVOS", False))
    limite_mensal_gratuito: int = field(default_factory=lambda: _env_int("LIMITE_MENSAL_GRATUITO", 5))
    limite_diario_gratuito: int = field(default_factory=lambda: _env_int("LIMITE_DIARIO_GRATUITO", 0))
    limite_mensal_assinante: int = field(default_factory=lambda: _env_int("LIMITE_MENSAL_ASSINANTE", 150))
    limite_diario_assinante: int = field(default_factory=lambda: _env_int("LIMITE_DIARIO_ASSINANTE", 30))
    preco_assinatura: str = field(default_factory=lambda: _env("PRECO_ASSINATURA", "R$ 29,90"))
    # Link de pagamento (Mercado Pago etc.). Vazio: a mensagem indica o e-mail.
    link_assinatura: str = field(default_factory=lambda: _env("LINK_ASSINATURA"))
    valor_assinatura: float = field(default_factory=lambda: _env_float("VALOR_ASSINATURA", 29.90))
    # Cobrança pelo Asaas (ver app/pagamentos.py). Sem a chave, ASSINAR não
    # aparece e as mensagens de limite indicam o link ou o e-mail acima.
    asaas_api_key: str = field(default_factory=lambda: _env("ASAAS_API_KEY"))
    asaas_ambiente: str = field(default_factory=lambda: _env("ASAAS_AMBIENTE", "sandbox"))
    # Senha que o Asaas manda em cada aviso de pagamento (asaas-access-token).
    asaas_webhook_token: str = field(default_factory=lambda: _env("ASAAS_WEBHOOK_TOKEN"))
    # Endereço público do serviço; o Render preenche sozinho.
    url_publica: str = field(default_factory=lambda: _env("RENDER_EXTERNAL_URL"))
    # Lembrete de vacina no mesversário. Só liga depois de o modelo de
    # mensagem ser aprovado pela Meta (ver docs/LEMBRETES.md).
    lembretes_ativos: bool = field(default_factory=lambda: _env_bool("LEMBRETES_ATIVOS", False))
    template_lembrete_vacina: str = field(
        default_factory=lambda: _env("TEMPLATE_LEMBRETE_VACINA", "lembrete_vacina_mesversario")
    )
    idioma_template: str = field(default_factory=lambda: _env("IDIOMA_TEMPLATE", "pt_BR"))
    # Busca na web das perguntas de vacina (web_search): US$ 10 por mil.
    custo_busca_web_usd: float = field(
        default_factory=lambda: _env_float("CUSTO_BUSCA_WEB_USD", 0.01)
    )
    # Onde ficam convites e contadores. Em produção, num disco persistente.
    db_path: str = field(default_factory=lambda: _env("DB_PATH", "data/lactai.db"))
    # Senha do painel /admin/piloto. Vazia = painel desligado.
    admin_token: str = field(default_factory=lambda: _env("ADMIN_TOKEN"))
    # Número do serviço, só para montar o link de convite no painel.
    numero_whatsapp: str = field(default_factory=lambda: _env("NUMERO_WHATSAPP"))
    # Em produção deixe ligado. Só desligue para testes locais sem APP_SECRET.
    require_signature: bool = field(
        default_factory=lambda: _env_bool("REQUIRE_SIGNATURE", True)
    )
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO").upper())

    def missing_core(self) -> list[str]:
        """O que *qualquer* canal precisa: o cérebro do agente.

        Só isto é exigido pelo protótipo web. Pedir credencial de WhatsApp
        para conversar no navegador contradiz o motivo de o protótipo
        existir — validar o conteúdo antes de haver número.
        """
        required = {
            "OPENAI_API_KEY": self.openai_api_key,
            "VECTOR_STORE_ID": self.vector_store_id,
        }
        return sorted(name for name, value in required.items() if not value)

    def missing_channel(self) -> list[str]:
        """O que o canal de WhatsApp precisa, além do núcleo."""
        if self.provider == PROVIDER_EVOLUTION:
            required = {
                "EVOLUTION_BASE_URL": self.evolution_base_url,
                "EVOLUTION_API_KEY": self.evolution_api_key,
                "EVOLUTION_INSTANCE": self.evolution_instance,
            }
        elif self.provider == PROVIDER_TWILIO:
            required = {
                "TWILIO_ACCOUNT_SID": self.twilio_account_sid,
                "TWILIO_AUTH_TOKEN": self.twilio_auth_token,
                "TWILIO_WHATSAPP_FROM": self.twilio_whatsapp_from,
            }
        else:
            required = {
                "VERIFY_TOKEN": self.verify_token,
                "WHATSAPP_TOKEN": self.whatsapp_token,
                "PHONE_NUMBER_ID": self.phone_number_id,
            }
            if self.require_signature:
                required["APP_SECRET"] = self.app_secret

        return sorted(name for name, value in required.items() if not value)

    def missing(self) -> list[str]:
        """Tudo que falta para o WhatsApp funcionar."""
        return sorted(set(self.missing_core()) | set(self.missing_channel()))

    @property
    def ready(self) -> bool:
        """Pronto para o WhatsApp."""
        return not self.missing()

    @property
    def web_ready(self) -> bool:
        """Pronto para o protótipo no navegador."""
        return not self.missing_core()


settings = Settings()
