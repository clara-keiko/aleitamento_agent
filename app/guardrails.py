"""Triagem clínica antes de qualquer chamada ao modelo.

Duas mudanças em relação à primeira versão:

1. Comparação com limite de palavra e sem acento. Antes, `"roxo" in texto`
   casava dentro de outras palavras e `"não respira"` não casava se a mãe
   escrevesse "nao respira" — justamente o caso mais grave.

2. Separação entre *relato* e *pergunta geral*. Antes, "posso amamentar se eu
   estiver com febre?" caía em encaminhamento médico e a mãe nunca recebia a
   orientação educativa. Agora a pergunta genérica é respondida com uma nota
   de segurança anexada; só o relato de sintoma dispara o encaminhamento puro.
"""

import re
import unicodedata
from dataclasses import dataclass

from app import idioma
from app.idioma import _

EMERGENCY_NOW = "EMERGENCY_NOW"
REFER_MEDICAL_CARE = "REFER_MEDICAL_CARE"
EDUCATIONAL_OK = "EDUCATIONAL_OK"


def normalize(text: str) -> str:
    """Minúsculas, sem acento, espaços colapsados."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFD", text.lower())
    without_accents = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", without_accents).strip()


# Sinais de emergência: sempre interrompem o fluxo, mesmo em pergunta geral.
EMERGENCY_PATTERNS = [
    r"\bnao (esta )?respira(ndo)?\b",
    r"\bparou de respirar\b",
    r"\bdificuldade (para|pra|de) respirar\b",
    r"\bfalta de ar\b",
    r"\bconvuls\w*",
    r"\b(roxo|roxa|arroxead\w+|cianotic\w+)\b",
    r"\b(desmaiou|inconsciente|nao acorda|desacordad\w+)\b",
    r"\bengasg\w+ (e|com) (nao|sem)\b",
    r"\bmole demais e nao responde\b",
    # Espanhol
    r"\bno (esta )?respira(ndo)?\b",
    r"\bdejo de respirar\b",
    r"\bdificultad (para|al) respirar\b",
    r"\b(le )?falta (el )?aire\b",
    r"\b(morado|morada|azulad[oa]|cianotic[oa])\b",
    r"\b(se desmayo|desmayad[oa]|no despierta|no reacciona)\b",
    r"\b(se esta ahogando|se ahoga|atragantad[oa])\b",
    # Inglês
    r"\b(not|isn'?t|is not|stopped) breathing\b",
    r"\b(can'?t|cannot|trouble|difficulty|struggling to|hard to) breath\w*",
    r"\b(seizure|seizing)\w*",
    r"\b(turn(ed|ing)? blue|blue lips|lips are blue)\b",
    r"\b(unconscious|unresponsive|passed out|fainted|won'?t wake( up)?)\b",
    r"\bchoking\b",
]

# Sinais de alerta: exigem avaliação, mas admitem dúvida educativa.
REFERRAL_PATTERNS = [
    r"\bfebre\b",
    r"\bfebril\b",
    r"\b3[89](\.|,)?\d?\s*(graus|c)\b",
    r"\b4[0-2](\.|,)?\d?\s*(graus|c)\b",
    r"\bmuito molinh\w+\b",
    r"\bmuito sonolent\w+\b",
    r"\bnao (quer |esta |ta |consegue )?mama\w*\b",
    r"\brecusa (o peito|mamar|a mama)\b",
    r"\bdesidrat\w+\b",
    r"\b(sem|pouco|pouca) (xixi|urina|fralda molhada)\b",
    r"\bsangue nas fezes\b",
    r"\b(vomita|vomitando) tudo\b",
    # Icterícia é descrita de várias formas: "olhos amarelos", "amarelo nos
    # olhos", "pele amarelada". Cobrimos as duas ordens.
    r"\b(pele|olhos?|corpo|rosto) \w{0,6} ?muito amarel\w+\b",
    r"\b(pele|olhos?|corpo|rosto) amarel\w+\b",
    r"\bamarel\w+ (n?[oa]s?|em) (pele|olhos?|corpo|rosto)\b",
    r"\bictericia\b",
    r"\bnao (esta )?ganhando peso\b",
    r"\bperdendo peso\b",
    r"\bmastite\b",
    r"\bpus\b",
    # Espanhol
    r"\bfiebre\b",
    r"\bno (quiere |puede )?mamar\b",
    r"\brechaza (el pecho|mamar)\b",
    r"\bdeshidrat\w+\b",
    r"\b(poco|poca|sin) (pipi|orina|panales? mojados?)\b",
    r"\bsangre en (las )?(heces|caca)\b",
    r"\bvomita todo\b",
    r"\b(piel|ojos) amarill\w+\b",
    r"\bictericia\b",
    r"\bno (esta )?(ganando|gana|sube de) peso\b",
    r"\bbajando de peso\b",
    r"\bmastitis\b",
    # Inglês
    r"\bfever\w*\b",
    r"\b(won'?t|doesn'?t|not|refus\w+ to) (feed|nurse|breastfeed)\w*",
    r"\brefus\w+ the breast\b",
    r"\bdehydrat\w+\b",
    r"\b(few|no) wet diapers?\b",
    r"\bblood in (the |his |her )?(stool|poop)\b",
    r"\bvomiting everything\b",
    r"\byellow (skin|eyes)\b",
    r"\bjaundice\w*\b",
    r"\bnot (gaining|putting on) weight\b",
    r"\blosing weight\b",
]

# Marcas de relato factual ("está acontecendo agora com a gente").
REPORT_PATTERNS = [
    r"\b(meu|minha) (bebe|filho|filha|neném|nenem|bb)\b",
    r"\b(ele|ela) (esta|ta|anda|fica|nao)\b",
    r"\b(estou|to|tou) com\b",
    r"\bestou sentindo\b",
    r"\besta com\b",
    r"\bta com\b",
    r"\bhoje (de manha|a noite|cedo)\b",
    r"\bdesde (ontem|hoje|essa|esta)\b",
    r"\bfaz \d+ (dias?|horas?)\b",
    # Espanhol
    r"\b(mi) (bebe|hijo|hija)\b",
    r"\b(el|ella) (esta|tiene)\b",
    r"\b(tengo|estoy con)\b",
    r"\bdesde (ayer|hoy|esta)\b",
    r"\bhace \d+ (dias?|horas?)\b",
    # Inglês
    r"\bmy (baby|son|daughter|newborn)\b",
    r"\b(he|she) (is|has|has been)\b",
    r"\bi (have|am|feel)\b",
    r"\bsince (yesterday|this morning|last night)\b",
    r"\bfor \d+ (days?|hours?)\b",
]

# Marcas de pergunta genérica ("quero entender o assunto").
GENERAL_QUESTION_PATTERNS = [
    r"^\s*(posso|pode|devo|deve)\b",
    r"\be (normal|verdade|seguro)\b",
    r"\bo que (e|significa|acontece)\b",
    r"\bcomo (faco|funciona|saber|identificar|prevenir)\b",
    r"\bem geral\b",
    r"\bquais (sao|os|as)\b",
    r"\bpor que\b",
    r"\bqual a diferenca\b",
    # Espanhol
    r"^\s*(puedo|se puede|debo|es normal|es seguro)\b",
    r"\bque (es|significa)\b",
    r"\bcomo (hago|saber|prevenir)\b",
    r"\bpor que\b",
    # Inglês
    r"^\s*(can|should|is it)\b",
    r"\bis it (normal|safe|true)\b",
    r"\bwhat (is|are|does)\b",
    r"\bhow (do|can|to)\b",
    r"\bwhy\b",
]


# Mensagens sociais. Sem isso, "obrigada!" cai na checagem de fundamentação,
# não acha citação na base e a mãe recebe "não encontrei isso no material" —
# resposta rude e confusa para quem só está agradecendo.
#
# Em vez de listar frases inteiras, listamos *fragmentos* sociais e aceitamos
# a mensagem como social só se ela for feita inteiramente deles. Assim
# "ok, entendi" e "oi, bom dia, tudo bem?" funcionam sem enumerar combinações.
SOCIAL_TOKENS = [
    # O nome do serviço: a mãe escreve "oi, LactAI" ou "obrigada, LactAI",
    # e o botão da landing já abre a conversa com "Oi, LactAI". Sem isto,
    # o cumprimento ia para o modelo e voltava como "não encontrei".
    r"lact ?ai",
    r"oi+",
    r"ola",
    r"opa",
    r"e ?ai",
    r"hey",
    r"alo+",
    r"bom dia",
    r"boa tarde",
    r"boa noite",
    r"muito obrigad[ao]",
    r"mto obrigad[ao]",
    r"obrigad[ao]",
    r"brigad[ao]",
    r"vlw",
    r"valeu",
    r"agradec\w*",
    r"ok(ay)?",
    r"ta bom",
    r"tudo bem",
    r"td bem",
    r"como vai",
    r"blz",
    r"beleza",
    r"certo",
    r"entendi(do)?",
    r"show",
    r"perfeito",
    r"otimo",
    r"legal",
    r"tchau",
    r"ate logo",
    r"ate mais",
    r"falou",
    r"bj(o?s)?",
    r"abraco",
    r"sim",
    r"nao",
    # Espanhol
    r"hola",
    r"buen(os|as) (dias|tardes|noches)",
    r"buenas",
    r"(muchas )?gracias",
    r"vale",
    r"de acuerdo",
    r"perfecto",
    r"chao",
    r"adios",
    r"si",
    r"no",
    # Inglês
    r"hello",
    r"hi+",
    r"good (morning|afternoon|evening|night)",
    r"thanks?( you)?( so much)?",
    r"thx",
    r"bye",
    r"great",
    r"cool",
    r"got it",
    r"yes",
]

_SOCIAL_ALTERNATIVES = "|".join(SOCIAL_TOKENS)
# Um ou mais fragmentos sociais, separados por vírgula/espaço, e nada mais.
_ONLY_SOCIAL = re.compile(
    rf"^(?:{_SOCIAL_ALTERNATIVES})(?:[,\s]+(?:{_SOCIAL_ALTERNATIVES}))*$"
)

# Mensagem só com emoji/pontuação também é social.
_ONLY_SYMBOLS = re.compile(r"^[\W\d_]+$", re.UNICODE)


def _matches(patterns: list[str], text: str) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def is_small_talk(text: str) -> bool:
    """True se a mensagem inteira for social, sem conteúdo de dúvida.

    Deliberadamente conservador: exige que *tudo* na mensagem seja social.
    "oi, meu bebê está com febre" não é small talk — e, de qualquer forma, a
    triagem clínica roda antes desta checagem no pipeline.
    """
    normalized = normalize(text).strip(" .!?,;")
    if not normalized:
        return False
    if len(normalized) > 60:
        return False
    if _ONLY_SYMBOLS.match(normalized):
        return True
    return bool(_ONLY_SOCIAL.match(normalized))


# Pergunta sobre medicamento (ou outra substância) na amamentação. Não muda a
# triagem: só acrescenta à resposta a indicação do e-Lactancia.
MEDICATION_PATTERNS = [
    r"\bremedi\w*",
    r"\bmedica(mento|cao|coes)\w*",
    r"\b(antibiotic|anti-?inflamatori|anticoncepciona|analgesic|antidepressiv"
    r"|antialergic|antitermic|ansiolitic|corticoide)\w*",
    r"\b(pilula|comprimido|xarope|pomada)s?\b",
    r"\bposso (tomar|usar)\b(?! (banho|sol)\b)",
    r"\bcompativel com (a )?(amamentacao|amamentar|aleitamento)\b",
    r"\b(dipirona|novalgina|paracetamol|tylenol|ibuprofeno|nimesulida|diclofenaco"
    r"|cetoprofeno|dorflex|buscopan|amoxicilina|azitromicina|cefalexina|omeprazol"
    r"|loratadina|desloratadina|prednisona|sertralina|fluoxetina|escitalopram"
    r"|domperidona|levotiroxina|metformina)\b",
    # Espanhol
    r"\b(medicamento|medicina|pastilla|jarabe)s?\b",
    r"\bpuedo tomar\b",
    r"\bcompatible con (la )?lactancia\b",
    # Inglês
    r"\b(medicine|medication|drug|pill|tablet|antibiotic|painkiller)s?\b",
    r"\bcan i take\b",
    r"\b(ibuprofen|acetaminophen|advil|motrin)\b",
]


# Pergunta de vacina: vai para a busca nos sites oficiais (SUS e SBIm), não
# para a base. "Hepatite" sozinha fica de fora: pode ser a mãe com hepatite
# perguntando se pode amamentar.
VACCINE_PATTERNS = [
    r"\bvacin\w*",
    r"\bimuniza\w*",
    r"\b(bcg|pentavalente|hexavalente|rotavirus|pneumococ\w*|meningococ\w*"
    r"|tetraviral|triplice viral|febre amarela|calendario vacinal)\b",
    r"\bvacun\w*",
    r"\b(vaccin\w*|immuniz\w*)",
]


def is_vaccine_question(text: str) -> bool:
    return _matches(VACCINE_PATTERNS, normalize(text))


def vaccine_fallback_message() -> str:
    return _(
        "Não consegui consultar os calendários oficiais agora. 🙈 Você pode "
        "ver direto nos sites:\n"
        "• SUS (gratuito): https://www.gov.br/saude/pt-br/vacinacao/calendario\n"
        "• Rede particular (SBIm): https://sbim.org.br\n\n"
        "E confira a caderneta na UBS ou com o pediatra."
    )


def is_medication_question(text: str) -> bool:
    return _matches(MEDICATION_PATTERNS, normalize(text))


@dataclass(frozen=True)
class RiskAssessment:
    level: str
    # Quando True, a resposta educativa sai acompanhada da nota de alerta.
    needs_safety_note: bool = False


def classify_risk(text: str) -> RiskAssessment:
    normalized = normalize(text)

    if _matches(EMERGENCY_PATTERNS, normalized):
        return RiskAssessment(EMERGENCY_NOW)

    if _matches(REFERRAL_PATTERNS, normalized):
        is_report = _matches(REPORT_PATTERNS, normalized)
        is_general = _matches(GENERAL_QUESTION_PATTERNS, normalized)

        # Relato explícito, ou frase sem cara de pergunta: encaminha direto.
        if is_report or not is_general:
            return RiskAssessment(REFER_MEDICAL_CARE)

        # Dúvida conceitual sobre um tema sensível: responde e alerta.
        return RiskAssessment(EDUCATIONAL_OK, needs_safety_note=True)

    return RiskAssessment(EDUCATIONAL_OK)


# ----------------------------------------------------------------------
# Mensagens fixas
# ----------------------------------------------------------------------

def emergency_message() -> str:
    return _(
        "⚠️ *Isso pode ser uma emergência.*\n\n"
        "Procure atendimento médico agora. Ligue *192* (SAMU) ou vá ao "
        "pronto-socorro mais próximo.\n\n"
        "Não consigo avaliar sinais de gravidade por mensagem."
    )


def medical_referral_message() -> str:
    return _(
        "O que você descreveu pode ser um sinal de alerta, e isso precisa ser "
        "avaliado por um profissional — não dá para checar isso por mensagem.\n\n"
        "Procure a *UBS*, o pediatra ou o pronto-atendimento hoje. "
        "Se aparecer dificuldade para respirar, sonolência fora do comum, "
        "recusa em mamar ou piora rápida, vá ao pronto-socorro imediatamente "
        "ou ligue *192*."
    )


def safety_note() -> str:
    return _(
        "\n\n⚠️ Isso vale como informação geral. Se estiver acontecendo com "
        "você ou com o bebê agora, procure avaliação de um profissional de saúde."
    )


# Nome legível dos arquivos da base, para a linha de fonte da resposta.
NOMES_DAS_FONTES = {
    "amamentacao_uso_medicamentos_outras_substancias": (
        "Ministério da Saúde — Amamentação e uso de medicamentos e outras "
        "substâncias (3ª ed., 2025)"
    ),
    "amamentacao-bases-cientificas": "Amamentação: bases científicas (4ª ed., 2016)",
    "caderneta_crianca": "Ministério da Saúde — Caderneta da Criança (7ª ed.)",
    "vacinas_brasil": "Calendário de vacinação (SBIm/SBP)",
    "appam_": "Material educativo AppAM",
}


def source_name(arquivo: str) -> str:
    chave = arquivo.lower()
    for prefixo, nome in NOMES_DAS_FONTES.items():
        if chave.startswith(prefixo):
            return nome
    return arquivo.rsplit(".", 1)[0].replace("_", " ")


def sources_footer(arquivos: list[str]) -> str:
    nomes: list[str] = []
    for arquivo in arquivos:
        nome = source_name(arquivo)
        if nome not in nomes:
            nomes.append(nome)
    if not nomes:
        return ""
    return "\n\n📚 _" + _("Fonte:") + " " + "; ".join(nomes) + "_"


def elactancia_note() -> str:
    return _(
        "\n\n💊 Para conferir se um medicamento é compatível com a amamentação, "
        "consulte também o *e-Lactancia* (www.e-lactancia.org), referência "
        "gratuita mantida por especialistas, em espanhol e inglês. Antes de "
        "tomar qualquer remédio, confirme com seu médico."
    )


def small_talk_message() -> str:
    return _(
        "Oi! Estou por aqui. 💙\n\n"
        "Pode perguntar sobre amamentação, pega, produção de leite, sono do "
        "bebê, doação de leite ou cuidados do dia a dia."
    )


def out_of_scope_message() -> str:
    return _(
        "Só consigo ajudar com dúvidas de *amamentação e cuidados com o bebê*, "
        "usando o material educativo da nossa base.\n\n"
        "Não encontrei essa resposta no material. Pode reformular a pergunta, "
        "ou levar essa dúvida ao seu profissional de saúde?"
    )


def unsupported_media_message() -> str:
    return _(
        "Por enquanto entendo *mensagens de texto e áudio* — e, para quem "
        "autorizou guardar, *fotos da página de vacinas da caderneta*. "
        "Pode me contar sua dúvida por escrito ou mandar um áudio curto?"
    )


def rate_limited_message() -> str:
    return _(
        "Recebi várias mensagens seguidas e preciso de uma pausa curta. "
        "Tente de novo em alguns minutos.\n\n"
        "Se for urgente, procure atendimento médico ou ligue *192*."
    )


def welcome_message(planos: str = "") -> str:
    """Enviada no primeiro contato: escopo, natureza automatizada e dados.

    Cobre de uma vez a política da Meta (bot restrito a um caso de uso, sem
    se apresentar como assistente de IA genérico) e a transparência que a
    LGPD exige no tratamento de dado de saúde.
    """
    return (
        _("Olá! Sou o assistente educativo de *amamentação e cuidados com o bebê*. "
          "Respondo de forma automatizada, com base em material técnico "
          "(Ministério da Saúde e literatura de aleitamento).\n\n"
          "*Importante:*\n"
          "• Não faço diagnóstico nem prescrevo tratamento.\n"
          "• Não substituo consulta com profissional de saúde.\n"
          "• Em emergência, ligue *192* (SAMU).\n\n"
          "Suas mensagens são usadas só para responder você. "
          "Envie *SAIR* a qualquer momento para encerrar e apagar seu histórico.")
        + "\n\n"
        + (planos + "\n\n" if planos else "")
        + _("Qual é a sua dúvida? Se quiser ideias do que perguntar, mande *DICAS*.")
        + "\n\n" + idioma.LINHA_DE_IDIOMA[idioma.atual()]
    )


def opt_out_message() -> str:
    return _(
        "Pronto, apaguei o histórico desta conversa. "
        "É só mandar uma mensagem quando quiser retomar. Cuide-se! 💙"
    )


OPT_OUT_KEYWORDS = {"sair", "parar", "cancelar", "stop", "descadastrar", "salir", "unsubscribe"}


def is_opt_out(text: str) -> bool:
    return normalize(text).strip(" .!") in OPT_OUT_KEYWORDS


# ----------------------------------------------------------------------
# Memória persistente e direitos da titular (ver app/memoria_persistente.py)
# ----------------------------------------------------------------------
DELETE_KEYWORDS = {
    "apagar", "apagar tudo", "apague tudo", "apagar meus dados",
    "excluir", "excluir meus dados", "excluir tudo",
    "borrar", "borrar todo", "borrar mis datos", "eliminar", "eliminar mis datos",
    "delete", "delete all", "delete everything", "delete my data", "erase",
}
MY_DATA_KEYWORDS = {"meus dados", "quais sao meus dados", "o que voce guardou", "mis datos", "my data"}
_SIM = {"1", "sim", "pode", "pode guardar", "quero", "ok", "aceito", "pode sim",
        "si", "puedes guardar", "si, puedes guardar", "claro", "yes", "yes, save", "sure"}
_NAO = {"2", "nao", "nao guarde", "nao quero", "nao precisa", "nao, obrigada", "nao obrigada",
        "no", "no guardes", "no gracias", "no, gracias", "no thanks", "no, thanks",
        "don't save", "dont save"}


def is_delete_command(text: str) -> bool:
    return normalize(text).strip(" .!") in DELETE_KEYWORDS


CONFIRM_KEYWORDS = {"confirmar", "confirmo", "pode apagar", "sim, apagar", "sim apagar", "confirm"}


def is_confirmation(text: str) -> bool:
    return normalize(text).strip(" .!") in CONFIRM_KEYWORDS


STORE_KEYWORDS = {"guardar", "quero guardar", "pode guardar minhas conversas", "save"}


def is_store_command(text: str) -> bool:
    """GUARDAR não autoriza nada sozinho: abre a pergunta com o texto inteiro."""
    return normalize(text).strip(" .!") in STORE_KEYWORDS


PROFILE_KEYWORDS = {"perfil", "questionario", "meu perfil", "atualizar perfil", "mi perfil", "profile", "my profile"}


def is_profile_command(text: str) -> bool:
    return normalize(text).strip(" .!") in PROFILE_KEYWORDS


REMINDER_STOP = {"parar lembretes", "parar lembrete", "cancelar lembretes", "sem lembretes",
                 "detener recordatorios", "stop reminders"}
REMINDER_START = {"lembretes", "lembrete", "quero lembretes", "ativar lembretes", "recordatorios", "reminders"}


def is_reminder_stop(text: str) -> bool:
    return normalize(text).strip(" .!") in REMINDER_STOP


def is_reminder_start(text: str) -> bool:
    return normalize(text).strip(" .!") in REMINDER_START


def reminders_question() -> str:
    return _(
        "📅 *Quer que eu te avise das vacinas?*\n\n"
        "No dia do mesversário em que houver vacina prevista no calendário do "
        "SUS, eu te mando uma mensagem. Para isso, guardo o seu número, "
        "protegido. Para parar, é só mandar *PARAR LEMBRETES*.\n\n"
        "*1* – Quero\n*2* – Não precisa"
    )


def reminders_yes_message() -> str:
    return _(
        "Combinado! 📅 No mesversário em que houver vacina prevista, eu te "
        "aviso. Para parar, mande *PARAR LEMBRETES*."
    )


def reminders_no_message() -> str:
    return _("Tudo bem, sem lembretes. Se mudar de ideia, mande *LEMBRETES*.")


def reminders_stopped_message() -> str:
    return _(
        "Pronto, não mando mais lembretes de vacina, e apaguei o seu número "
        "que estava guardado para isso. Se quiser de volta, mande *LEMBRETES*."
    )


def reminders_need_consent_message() -> str:
    return _(
        "Consigo te avisar das vacinas no mesversário — mas, para isso, preciso "
        "guardar a data de nascimento do bebê, e isso pede a sua autorização. "
        "Mande *GUARDAR* para ver como funciona."
    )


def reminders_need_profile_message() -> str:
    return _(
        "Para eu te avisar das vacinas, preciso saber a data de nascimento do "
        "bebê. Mande *PERFIL* para responder rapidinho."
    )


PLAN_KEYWORDS = {"plano", "meu plano", "minhas perguntas", "quantas perguntas tenho", "mi plan", "my plan", "plan"}


def is_plan_command(text: str) -> bool:
    return normalize(text).strip(" .!?") in PLAN_KEYWORDS


HELP_KEYWORDS = {"dicas", "dica", "ajuda", "menu", "o que posso perguntar",
                 "o que voce faz", "o que voce sabe", "como funciona",
                 "consejos", "ayuda", "tips", "help"}


def is_help_command(text: str) -> bool:
    return normalize(text).strip(" .!?") in HELP_KEYWORDS


SUBSCRIBE_KEYWORDS = {"assinar", "quero assinar", "assinar plus", "assinar lactai plus", "assinatura",
                      "suscribir", "suscribirme", "suscribirse", "subscribe"}
CANCEL_SUBSCRIPTION_KEYWORDS = {"cancelar assinatura", "cancelar a assinatura", "cancelar plano", "cancelar plus",
                                "cancelar suscripcion", "cancelar la suscripcion",
                                "cancel subscription", "cancel my subscription", "cancel plan"}


def is_subscribe_command(text: str) -> bool:
    return normalize(text).strip(" .!?") in SUBSCRIBE_KEYWORDS


def is_cancel_subscription_command(text: str) -> bool:
    return normalize(text).strip(" .!?") in CANCEL_SUBSCRIPTION_KEYWORDS


FAMILY_KEYWORDS = {"familia", "modo familia", "minha familia", "mi familia", "family", "my family", "family mode"}
LEAVE_FAMILY_KEYWORDS = {"sair da familia", "salir de la familia", "leave family", "leave the family"}


def is_family_command(text: str) -> bool:
    return normalize(text).strip(" .!?") in FAMILY_KEYWORDS


def is_leave_family_command(text: str) -> bool:
    return normalize(text).strip(" .!") in LEAVE_FAMILY_KEYWORDS


def remove_member_final(text: str) -> str | None:
    """"REMOVER 1234" -> "1234"."""
    achado = re.fullmatch(r"(?:remover|quitar|remove)\s+(\d{4})", normalize(text).strip(" .!"))
    return achado[1] if achado else None


def is_my_data_command(text: str) -> bool:
    return normalize(text).strip(" .!?") in MY_DATA_KEYWORDS


def consent_answer(text: str) -> bool | None:
    """Resposta à pergunta de memória: True, False ou None (não é resposta)."""
    resposta = normalize(text).strip(" .!")
    if resposta in _SIM:
        return True
    if resposta in _NAO:
        return False
    return None


def memory_consent_question(url_politica: str = "") -> str:
    """Consentimento específico e destacado (LGPD art. 11, I e art. 14).

    Diz o que é guardado, para quê, por quanto tempo, como apagar e onde ler
    a política inteira. Mudou o texto, muda VERSAO_MEMORIA: a prova do
    consentimento aponta a versão lida.
    """
    politica = (
        _("Todos os detalhes: {url}").format(url=idioma.com_idioma(url_politica)) + "\n\n"
        if url_politica else ""
    )
    return _(
        "📒 *Posso guardar nossas conversas?*\n\n"
        "Com isso, eu consigo te ajudar melhor:\n"
        "• lembro do que você já me contou, sem você precisar repetir;\n"
        "• levo em conta a idade do bebê, como ele mama e o que já aconteceu, "
        "e a resposta fica mais certeira para o seu caso.\n\n"
        "Se preferir não guardar, *tudo bem*: continuo respondendo suas "
        "dúvidas do mesmo jeito, só não lembro de uma conversa para a outra.\n\n"
        "O que fica guardado inclui informações de saúde, protegidas e usadas "
        "só para te atender. Se você passar 1 ano sem conversar comigo, sua "
        "conta fica inativa e é apagada 2 anos depois. Para apagar antes, "
        "mande *APAGAR*.\n\n"
        "{politica}"
        "*1* – Pode guardar\n"
        "*2* – Não guarde"
    ).format(politica=politica)


def memory_already_stored_message() -> str:
    return _(
        "Já estou guardando nossas conversas. 💛 Para ver o que guardei, mande "
        "*MEUS DADOS*. Para apagar tudo, *APAGAR*."
    )


def memory_consent_yes_message() -> str:
    return _(
        "Combinado! A partir de agora eu lembro das nossas conversas. 💛\n\n"
        "Para ver o que guardei, mande *MEUS DADOS*. Para apagar tudo, *APAGAR*."
    )


def memory_consent_no_message() -> str:
    return _(
        "Tudo bem, não vou guardar nada. Continuo respondendo suas dúvidas "
        "normalmente. Se mudar de ideia, é só mandar *GUARDAR*."
    )


def delete_confirmation_request() -> str:
    return _(
        "Tem certeza? Isso apaga *tudo* o que eu guardei — nossas conversas e "
        "as informações do bebê — e não pode ser desfeito.\n\n"
        "Para confirmar, mande *CONFIRMAR*. Se mudou de ideia, é só continuar "
        "conversando normalmente."
    )


def deleted_message() -> str:
    return _(
        "Pronto, apaguei tudo o que estava guardado sobre você e o bebê. "
        "Se quiser voltar, é só mandar uma mensagem. Cuide-se! 💙"
    )


def my_data_message(dados: dict) -> str:
    if not dados.get("conta_desde") and not dados.get("consentimentos"):
        return _(
            "Não tenho nada guardado sobre você: nossas conversas não são "
            "armazenadas. Para eu passar a lembrar, mande *GUARDAR*."
        )
    nomes = {"memoria": _("Guardar conversas"), "lembretes": _("Lembretes de vacina"),
             "melhoria": _("Uso para melhorar o serviço"), "familia": _("Modo família")}
    linhas = [_("📒 *O que eu tenho guardado sobre você:*") + "\n"]
    if dados.get("conta_desde"):
        linhas.append(_("• Conversas guardadas desde {data}").format(data=f"{dados['conta_desde']:%d/%m/%Y}"))
        linhas.append(_("• {n} mensagens (suas e minhas)").format(n=dados["mensagens"]))
        linhas.append(_("• {bebes} bebê(s), {registros} anotações").format(
            bebes=dados["bebes"], registros=dados["registros_do_bebe"]))
    else:
        linhas.append(_("• Nenhuma conversa guardada"))
    if dados.get("perfil_texto"):
        linhas.append("\n" + _("*Perfil:*"))
        linhas.extend(f"• {linha}" for linha in dados["perfil_texto"].split("\n"))
    linhas.append("\n" + _("*Suas autorizações:*"))
    for finalidade, decisao in dados.get("consentimentos", {}).items():
        estado = _("sim") if decisao["aceito"] else _("não")
        linhas.append(f"• {nomes.get(finalidade, finalidade)}: {estado} ({decisao['em']:%d/%m/%Y})")
    linhas.append("\n" + _(
        "Para apagar tudo, mande *APAGAR*. Para uma cópia completa, escreva "
        "para o e-mail da política de privacidade."
    ))
    return "\n".join(linhas)


# ----------------------------------------------------------------------
# Fase de testes (ver app/piloto.py)
# ----------------------------------------------------------------------
# Toda mensagem desta seção que pode chegar a alguém fora do atendimento
# normal leva o 192. Quem escreve pode estar numa emergência, e o limite de
# uso nunca pode ser o motivo de uma mãe ficar sem saber para onde ligar.


def pilot_welcome_message(limite_diario: int) -> str:
    limite = (
        _("Nesta fase, cada pessoa pode fazer até *{n} perguntas por dia*.").format(n=limite_diario) + " "
        if limite_diario
        else ""
    )
    return (
        _("Pronto, seu número entrou na *fase de testes do LactAI*! 💛") + "\n\n"
        + _("Pode mandar suas dúvidas sobre amamentação e cuidados com o bebê, "
            "por texto ou por áudio.") + " "
        + limite
        + _("Sua opinião é o que vai fazer o serviço melhorar: quando quiser, "
            "conte o que achou das respostas.")
    )


def pilot_late_welcome_message(limite_diario: int) -> str:
    """Para quem pediu para entrar e ficou sem resposta, liberado pelo painel."""
    return (
        _("Oi! Você pediu para entrar na fase de testes do LactAI e nosso número "
          "ficou fora do ar por um tempo. Desculpe a demora!") + "\n\n"
        + pilot_welcome_message(limite_diario)
    )


def pilot_already_member_message() -> str:
    return _("Você já faz parte da fase de testes. É só mandar a sua dúvida. 😊")


def pilot_invite_full_message() -> str:
    return _(
        "As vagas deste convite para a fase de testes já foram preenchidas. "
        "Se você acha que deveria participar, fale com quem te enviou o link.\n\n"
        "Em caso de emergência com o bebê, ligue *192*."
    )


def pilot_closed_message() -> str:
    return _(
        "Oi! O LactAI está numa *fase de testes fechada*, só para quem "
        "recebeu convite. Se você recebeu um link de convite, toque nele "
        "para entrar.\n\n"
        "Em caso de emergência com o bebê, ligue *192*."
    )


def daily_limit_message(limite: int) -> str:
    return _(
        "Você chegou ao limite de {limite} perguntas de hoje nesta fase de "
        "testes. A contagem recomeça amanhã. 💛\n\n"
        "Se for uma situação urgente com o bebê, procure atendimento ou "
        "ligue *192*."
    ).format(limite=limite)


def budget_exhausted_message() -> str:
    return _(
        "O LactAI atingiu o limite de uso da fase de testes por enquanto, e "
        "não consegue responder novas perguntas agora.\n\n"
        "Se for uma situação urgente com o bebê, procure atendimento ou "
        "ligue *192*."
    )
