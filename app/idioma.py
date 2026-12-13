"""Idioma da conversa: português (padrão), espanhol ou inglês.

O idioma vale por pessoa e é definido no começo de cada mensagem tratada
(ver MessagePipeline.handle). Os textos fixos são escritos em português e
passam por `_()`, que devolve a tradução do idioma atual a partir de
app/traducoes.py. Um teste garante que todo `_("...")` tem tradução.

Assim nenhuma função de mensagem precisa receber o idioma como parâmetro: o
idioma acompanha a mensagem que está sendo tratada (ContextVar), e cada
thread de atendimento tem o seu.
"""

import re
from contextvars import ContextVar

from app.logging_utils import get_logger

log = get_logger(__name__)

PT, ES, EN = "pt", "es", "en"
IDIOMAS = (PT, ES, EN)
NOMES = {PT: "Português", ES: "Español", EN: "English"}
# Código de idioma dos modelos de mensagem da Meta.
CODIGO_META = {PT: "pt_BR", ES: "es", EN: "en_US"}
# Para o modelo de linguagem: em que idioma responder.
NOME_PARA_O_MODELO = {PT: "português do Brasil", ES: "espanhol", EN: "inglês"}

_atual: ContextVar[str] = ContextVar("idioma", default=PT)
_faltando_avisado: set[str] = set()


def definir(idioma: str | None) -> None:
    _atual.set(idioma if idioma in IDIOMAS else PT)


def atual() -> str:
    return _atual.get()


def _(texto: str) -> str:
    """Tradução do texto fixo para o idioma atual (português passa direto)."""
    idioma = _atual.get()
    if idioma == PT:
        return texto
    from app.traducoes import TRADUCOES

    traducao = TRADUCOES.get(texto)
    if traducao is None:
        # Nunca deixa a pessoa sem mensagem: vai em português e avisa no log.
        if texto not in _faltando_avisado:
            _faltando_avisado.add(texto)
            log.error("sem tradução (%s): %r", idioma, texto[:80])
        return texto
    return traducao[0] if idioma == ES else traducao[1]


def decimal(valor: float, casas: int | None = None) -> str:
    """5.2 -> "5,2" em português e espanhol; "5.2" em inglês."""
    texto = f"{valor:.{casas}f}" if casas is not None else f"{valor:g}"
    return texto if _atual.get() == EN else texto.replace(".", ",")


def N_(texto: str) -> str:
    """Marca um texto fixo guardado em constante: a tradução acontece onde
    ele é usado, com `_(CONSTANTE)`, porque o idioma só é conhecido na hora."""
    return texto


def com_idioma(url: str) -> str:
    """Link de página pública na versão do idioma atual."""
    idioma = _atual.get()
    if idioma == PT or not url:
        return url
    return f"{url}{'&' if '?' in url else '?'}idioma={idioma}"


# ----------------------------------------------------------------------
# Escolha do idioma
# ----------------------------------------------------------------------
_PEDIDOS = {
    PT: {"portugues", "em portugues", "portuguese", "portugues por favor"},
    ES: {"espanol", "en espanol", "espanhol", "spanish", "castellano"},
    EN: {"english", "in english", "ingles", "en ingles"},
}
MENU_KEYWORDS = {"idioma", "idiomas", "language", "languages", "lingua", "lengua"}


def _limpo(texto: str) -> str:
    from app.guardrails import normalize

    return normalize(texto).strip(" .!?")


def pedido_de_idioma(texto: str) -> str | None:
    """"ESPAÑOL", "english", "português" -> código do idioma."""
    limpo = _limpo(texto)
    for idioma, pedidos in _PEDIDOS.items():
        if limpo in pedidos:
            return idioma
    return None


def e_menu(texto: str) -> bool:
    return _limpo(texto) in MENU_KEYWORDS


def escolha_do_menu(texto: str) -> str | None:
    """Resposta ao menu: 1, 2, 3 ou o nome do idioma."""
    limpo = _limpo(texto)
    return {"1": PT, "2": ES, "3": EN}.get(limpo) or pedido_de_idioma(texto)


MENU = (
    "🌐 *Idioma / Language*\n"
    "1 – Português\n"
    "2 – Español\n"
    "3 – English"
)

LINHA_DE_IDIOMA = {
    # Vai no fim das boas-vindas, sempre nos outros dois idiomas.
    PT: "🌐 ¿Prefiere español? Envíe *ESPAÑOL*. · Prefer English? Send *ENGLISH*.",
    ES: "🌐 Para português, envie *PORTUGUÊS*. · Prefer English? Send *ENGLISH*.",
    EN: "🌐 Para português, envie *PORTUGUÊS*. · ¿Prefiere español? Envíe *ESPAÑOL*.",
}

CONFIRMACAO = {
    PT: "Combinado, vamos conversar em português. 🇧🇷",
    ES: "De acuerdo, hablaremos en español. 🌎",
    EN: "Got it, we'll talk in English. 🌎",
}


# ----------------------------------------------------------------------
# Detecção no primeiro contato
# ----------------------------------------------------------------------
# Palavras que quase só aparecem num dos idiomas. Português não precisa de
# lista: é o padrão.
_MARCAS = {
    ES: {"hola", "buenas", "buenos", "quiero", "necesito", "tengo", "leche", "pecho",
         "lactancia", "usted", "gracias", "senora", "mi bebe", "amamantar", "puedo",
         "hijo", "hija", "porfavor", "cuanto", "cuando", "donde", "pregunta", "pruebas",
         "una", "el", "los", "en la", "de la", "es", "y"},
    EN: {"hello", "hi", "hey there", "the", "my", "baby", "breastfeeding", "breastfeed",
         "what", "how", "is", "milk", "please", "thanks", "thank you", "want", "need",
         "should", "can i", "i", "good morning", "newborn", "feeding"},
}


def detectar(texto: str) -> str | None:
    """Espanhol ou inglês com segurança; None na dúvida (fica o português)."""
    limpo = _limpo(texto)
    if not limpo:
        return None
    palavras = re.findall(r"[a-z]+", limpo)
    pares = {" ".join(palavras[i:i + 2]) for i in range(len(palavras) - 1)}
    termos = set(palavras) | pares
    pontos = {idioma: len(termos & marcas) for idioma, marcas in _MARCAS.items()}
    melhor = max(pontos, key=pontos.get)
    if pontos[melhor] == 0 or list(pontos.values()).count(pontos[melhor]) > 1:
        return None
    # Uma marca basta numa mensagem curta ("hola", "hello"); em texto longo,
    # pede duas, para não confundir com palavra solta.
    minimo = 1 if len(palavras) <= 4 else 2
    return melhor if pontos[melhor] >= minimo else None
