"""Planos e limites de uso por pessoa.

A unidade é a pergunta que chama o modelo (pergunta comum, vacina, foto da
caderneta), contada em uso_do_modelo. Emergência, cumprimento, comandos e
questionário não contam. Cada plano tem um teto mensal e um diário, contra
abuso.

Ciclo: o gratuito vira no dia 1º; o pago, no dia da assinatura (assinou dia
20, renova todo dia 20 — no último dia do mês quando ele for mais curto).
"""

import calendar
import datetime as dt
from dataclasses import dataclass

from app import idioma
from app.idioma import N_, _
from app.piloto import BRASILIA

GRATUITO = "gratuito"
PLUS = "plus"


@dataclass(frozen=True)
class Plano:
    nome: str
    rotulo: str
    mensal: int
    diario: int


def planos(settings) -> dict[str, Plano]:
    return {
        GRATUITO: Plano(GRATUITO, N_("gratuito"), settings.limite_mensal_gratuito,
                        settings.limite_diario_gratuito),
        PLUS: Plano(PLUS, "LactAI Plus", settings.limite_mensal_assinante,
                           settings.limite_diario_assinante),
    }


def _no_mes(ano: int, mes: int, dia: int) -> dt.date:
    return dt.date(ano, mes, min(dia, calendar.monthrange(ano, mes)[1]))


def ciclo(ancora_dia: int, hoje: dt.date) -> tuple[dt.date, dt.date]:
    """(início, próximo início) do ciclo mensal que contém `hoje`."""
    inicio = _no_mes(hoje.year, hoje.month, ancora_dia)
    if inicio > hoje:
        ano, mes = (hoje.year - 1, 12) if hoje.month == 1 else (hoje.year, hoje.month - 1)
        inicio = _no_mes(ano, mes, ancora_dia)
    ano, mes = (inicio.year + 1, 1) if inicio.month == 12 else (inicio.year, inicio.month + 1)
    return inicio, _no_mes(ano, mes, ancora_dia)


@dataclass(frozen=True)
class Situacao:
    plano: Plano
    usados_mes: int
    usados_dia: int
    renova_em: dt.date

    @property
    def restantes(self) -> int:
        return max(self.plano.mensal - self.usados_mes, 0)


def situacao(memoria, settings, numero: str, agora: dt.datetime) -> Situacao:
    hoje = agora.astimezone(BRASILIA).date()
    assinatura = memoria.assinatura(numero)
    tabela = planos(settings)
    if assinatura and assinatura["pago_ate"] >= hoje:
        plano, ancora = tabela[assinatura["plano"]], assinatura["inicio"].day
    else:
        plano, ancora = tabela[GRATUITO], 1
    inicio, proximo = ciclo(ancora, hoje)

    def meia_noite(dia: dt.date) -> dt.datetime:
        return dt.datetime.combine(dia, dt.time(), tzinfo=BRASILIA)

    return Situacao(
        plano=plano,
        usados_mes=memoria.usos_entre(numero, meia_noite(inicio), meia_noite(proximo)),
        usados_dia=memoria.usos_entre(numero, meia_noite(hoje), meia_noite(hoje + dt.timedelta(days=1))),
        renova_em=proximo,
    )


# ----------------------------------------------------------------------
# Mensagens
# ----------------------------------------------------------------------

def aviso_de_planos(settings) -> str:
    """Vai nas boas-vindas: ninguém deve descobrir que há limite só quando
    ele acaba."""
    if not settings.planos_ativos:
        return ""
    return _(
        "*Quanto custa:* o plano gratuito tem *{gratis} "
        "perguntas por mês*, sem cartão e sem cobrança automática. Quem quiser "
        "mais pode assinar o *LactAI Plus* ({preco}/mês, "
        "{plus} perguntas). Preços, pagamento, "
        "cancelamento e reembolso: {planos}"
    ).format(gratis=settings.limite_mensal_gratuito, preco=settings.preco_assinatura,
             plus=settings.limite_mensal_assinante, planos=idioma.com_idioma(settings.url_planos))


def _como_assinar(settings) -> str:
    if settings.asaas_api_key:
        return _(
            "Para assinar, mande *ASSINAR*. Como funciona o pagamento, o "
            "cancelamento e o reembolso: {planos}"
        ).format(planos=idioma.com_idioma(settings.url_planos))
    if settings.link_assinatura:
        return _("Para assinar: {link}").format(link=settings.link_assinatura)
    return _("Para assinar, escreva para clara@watanabeaitech.com.")


def _nome(plano) -> str:
    return _(plano.rotulo) if plano.nome == GRATUITO else plano.rotulo


def mensagem_limite_mensal(s: Situacao, settings) -> str:
    if s.plano.nome == PLUS:
        texto = _("Você usou as {n} perguntas do LactAI Plus deste mês. 💛 Elas voltam em {data}.")
    else:
        texto = _("Você usou as {n} perguntas do plano gratuito deste mês. 💛 Elas voltam em {data}.")
    texto = texto.format(n=s.plano.mensal, data=f"{s.renova_em:%d/%m}")
    if s.plano.nome == GRATUITO:
        texto += "\n\n" + _(
            "Com o *LactAI Plus* ({preco}/mês), são {plus} perguntas por mês."
        ).format(preco=settings.preco_assinatura, plus=settings.limite_mensal_assinante)
        texto += " " + _como_assinar(settings)
    return texto + "\n\n" + _("Em caso de emergência com o bebê, ligue *192*.")


def mensagem_limite_diario(s: Situacao) -> str:
    return _(
        "Você chegou ao limite de {n} perguntas de hoje. A contagem "
        "recomeça amanhã. 💛\n\nSe for uma situação urgente com o bebê, procure "
        "atendimento ou ligue *192*."
    ).format(n=s.plano.diario)


def aviso_de_restantes(s: Situacao) -> str:
    """Depois de responder: avisa quando faltam poucas (já descontada esta)."""
    restantes = s.restantes - 1
    if s.plano.nome != GRATUITO or restantes > 2:
        return ""
    if restantes <= 0:
        texto = _("Esta foi a última pergunta do plano gratuito deste mês. Elas voltam em {data}.").format(
            data=f"{s.renova_em:%d/%m}")
    elif restantes == 1:
        texto = _("Resta 1 pergunta do plano gratuito este mês.")
    else:
        texto = _("Restam {n} perguntas do plano gratuito este mês.").format(n=restantes)
    return f"\n\n_{texto}_"


def mensagem_meu_plano(s: Situacao, assinatura_ligada: bool = False) -> str:
    texto = _(
        "📋 *Seu plano: {plano}*\n"
        "• {usadas} de {total} perguntas usadas neste ciclo\n"
        "• Renova em {data}\n\n"
        "Emergências, cumprimentos e comandos não contam."
    ).format(plano=_nome(s.plano), usadas=s.usados_mes, total=s.plano.mensal,
             data=f"{s.renova_em:%d/%m/%Y}")
    if assinatura_ligada and s.plano.nome == GRATUITO:
        texto += "\n\n" + _("Para assinar o LactAI Plus: *ASSINAR*.")
    elif assinatura_ligada and s.plano.nome == PLUS:
        texto += "\n\n" + _("Para cancelar a renovação: *CANCELAR ASSINATURA*.")
    return texto
