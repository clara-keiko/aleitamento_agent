"""Ideias do que perguntar, depois do PERFIL ou com o comando DICAS.

As sugestões seguem a fase (gestação, bebê pequeno, bebê maior) e só
apontam para assuntos que a base de material do LactAI cobre: preparação
para amamentar, livre demanda, pega, sono, papel do pai, doação de leite,
remédios na amamentação, caderneta e vacinas (SUS e SBIm).
"""

import datetime as dt

GESTACAO = [
    "Como me preparar para amamentar ainda na gravidez?",
    "Como é a primeira mamada depois do parto?",
    "Como o pai (ou parceria) pode ajudar na amamentação?",
    "Quais vacinas são indicadas na gestação?",
]

ATE_6_MESES = [
    "Quantas vezes por dia o bebê deve mamar?",
    "Como saber se a pega está certa? Está doendo para amamentar.",
    "O bebê acorda muito à noite. Isso é normal?",
    "Posso tomar remédio para dor de cabeça amamentando?",
    "Como faço para doar leite materno?",
]

DEPOIS_DE_6_MESES = [
    "Até quando é recomendado amamentar?",
    "Como fica a amamentação junto com a comida?",
    "Quais vacinas o bebê toma nesta idade?",
    "O bebê ainda acorda à noite para mamar. Isso é normal?",
    "Posso tomar remédio amamentando?",
]


def _meses(nascimento: dt.date, hoje: dt.date) -> int:
    meses = (hoje.year - nascimento.year) * 12 + hoje.month - nascimento.month
    return meses - 1 if hoje.day < nascimento.day else meses


def _exemplos(perfil: dict | None, hoje: dt.date) -> tuple[str, list[str]]:
    perfil = perfil or {}
    bebes = perfil.get("bebes") or []
    if bebes:
        mais_novo = max(b["nascimento"] for b in bebes)
        if _meses(mais_novo, hoje) < 6:
            return "para essa fase do bebê", ATE_6_MESES
        return "para essa fase do bebê", DEPOIS_DE_6_MESES
    if perfil.get("gestante"):
        return "para a gestação", GESTACAO
    # Sem fase conhecida: um pouco de cada.
    return "", [GESTACAO[0], ATE_6_MESES[0], ATE_6_MESES[1], ATE_6_MESES[3]]


def mensagem_de_sugestoes(perfil: dict | None, hoje: dt.date, audio: bool = True) -> str:
    fase, exemplos = _exemplos(perfil, hoje)
    titulo = f"💡 *Ideias do que me perguntar {fase}:*" if fase else "💡 *Ideias do que me perguntar:*"
    linhas = [titulo] + [f"• _{e}_" for e in exemplos]
    linhas += [
        "",
        "*E também:*",
        "• 📸 Mande uma *foto da página de vacinas da caderneta*: eu anoto as "
        "vacinas que o bebê já tomou.",
        "• 💉 Pergunte das *vacinas*: eu separo o que tem no SUS e o que é da "
        "rede particular, com a idade de cada uma.",
        "• 📋 *MEUS DADOS* mostra o que eu guardei; *PERFIL* atualiza.",
        "",
        "Pode perguntar do seu jeito" + (", por texto ou áudio." if audio else ", por texto."),
        "_Para ver estas ideias de novo, mande *DICAS*._",
    ]
    return "\n".join(linhas)
