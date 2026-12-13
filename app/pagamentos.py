"""Cobrança do LactAI Plus pelo Asaas.

Fluxo:
1. A pessoa manda ASSINAR. O LactAI cria (uma vez) um link de pagamento
   recorrente mensal só dela e manda no WhatsApp. No Asaas ela escolhe Pix,
   cartão ou boleto e preenche nome e CPF — o LactAI nunca vê o CPF.
2. Cada pagamento confirmado chega como aviso (webhook) com o id do link.
   O LactAI acha a pessoa pelo link e estende o Plus por um mês (mais 3 dias
   de tolerância), uma vez por pagamento.
3. CANCELAR ASSINATURA cancela a recorrência no Asaas; o que já foi pago
   continua valendo até o fim.

Docs: https://docs.asaas.com (links de pagamento, assinaturas, webhooks).
"""

import calendar
import datetime as dt
import hmac

import requests

from app import idioma
from app.idioma import N_, _
from app.logging_utils import get_logger

log = get_logger(__name__)

BASES = {
    "sandbox": "https://api-sandbox.asaas.com/v3",
    "producao": "https://api.asaas.com/v3",
}
EVENTOS_DE_PAGAMENTO = {"PAYMENT_CONFIRMED", "PAYMENT_RECEIVED"}
# Direito de arrependimento (CDC art. 49): contado do pagamento.
ARREPENDIMENTO = dt.timedelta(days=7)
TOLERANCIA = dt.timedelta(days=3)
TIMEOUT = 20


def mais_um_mes(dia: dt.date) -> dt.date:
    ano, mes = (dia.year + 1, 1) if dia.month == 12 else (dia.year, dia.month + 1)
    return dt.date(ano, mes, min(dia.day, calendar.monthrange(ano, mes)[1]))


def ambiente(settings) -> str:
    """A chave diz de que ambiente é ($aact_prod_ ou $aact_hmlg_); só sem
    prefixo conhecido vale ASAAS_AMBIENTE. Chave e ambiente trocados davam 401."""
    chave = settings.asaas_api_key or ""
    if chave.startswith("$aact_prod_"):
        return "producao"
    if chave.startswith("$aact_hmlg_"):
        return "sandbox"
    return settings.asaas_ambiente if settings.asaas_ambiente in BASES else "sandbox"


class ErroDoAsaas(RuntimeError):
    pass


class Asaas:
    def __init__(self, settings, post=requests.post, get=requests.get, delete=requests.delete):
        self.settings = settings
        self.base = BASES[ambiente(settings)]
        self._post, self._get, self._delete = post, get, delete

    @property
    def _cabecalhos(self) -> dict:
        # O Asaas exige User-Agent nas contas novas.
        return {
            "access_token": self.settings.asaas_api_key,
            "Content-Type": "application/json",
            "User-Agent": "LactAI",
        }

    def _verificar(self, resposta, acao: str) -> dict:
        if resposta.status_code >= 400:
            # O corpo é o erro do Asaas, não dado de usuário.
            raise ErroDoAsaas(f"{acao}: HTTP {resposta.status_code} {resposta.text[:300]}")
        return resposta.json() if resposta.text else {}

    def criar_link_recorrente(self) -> dict:
        corpo = {
            "name": "LactAI Plus",
            "description": (
                f"{self.settings.limite_mensal_assinante} perguntas por mês no LactAI, "
                "assistente de amamentação no WhatsApp. Renovação mensal; cancele quando quiser."
            ),
            "value": self.settings.valor_assinatura,
            "billingType": "UNDEFINED",  # a pessoa escolhe Pix, cartão ou boleto
            "chargeType": "RECURRENT",
            "subscriptionCycle": "MONTHLY",
            "dueDateLimitDays": 3,
        }
        resposta = self._post(f"{self.base}/paymentLinks", json=corpo,
                              headers=self._cabecalhos, timeout=TIMEOUT)
        return self._verificar(resposta, "criar link")

    def reembolsar(self, pagamento_id: str) -> None:
        """Devolução integral pelo mesmo meio do pagamento."""
        resposta = self._post(f"{self.base}/payments/{pagamento_id}/refund",
                              json={"description": "Arrependimento em 7 dias (LactAI Plus)"},
                              headers=self._cabecalhos, timeout=TIMEOUT)
        self._verificar(resposta, "reembolsar")

    def cancelar_assinatura(self, assinatura_id: str) -> None:
        resposta = self._delete(f"{self.base}/subscriptions/{assinatura_id}",
                                headers=self._cabecalhos, timeout=TIMEOUT)
        self._verificar(resposta, "cancelar assinatura")

    def garantir_webhook(self, url: str, token: str, email: str) -> str:
        """Registra o aviso de pagamentos no Asaas, se ainda não houver um
        para esta URL. Assim não há passo manual no painel do Asaas."""
        resposta = self._get(f"{self.base}/webhooks", headers=self._cabecalhos, timeout=TIMEOUT)
        existentes = self._verificar(resposta, "listar webhooks").get("data", [])
        if any(w.get("url") == url for w in existentes):
            return "ja_existia"
        corpo = {
            "name": "LactAI",
            "url": url,
            "email": email,
            "enabled": True,
            "interrupted": False,
            "authToken": token,
            "sendType": "SEQUENTIALLY",
            "events": sorted(EVENTOS_DE_PAGAMENTO | {"PAYMENT_REFUNDED"}),
        }
        resposta = self._post(f"{self.base}/webhooks", json=corpo,
                              headers=self._cabecalhos, timeout=TIMEOUT)
        self._verificar(resposta, "criar webhook")
        return "criado"


def garantir_chave_pix(asaas: "Asaas") -> str:
    """Sem chave Pix cadastrada, o Asaas não oferece Pix na página de
    pagamento. Cria uma chave aleatória (EVP), a única que a API permite,
    se a conta ainda não tiver nenhuma ativa. A conta precisa estar aprovada
    (documentos e prova de vida); se não estiver, o Asaas recusa e o motivo
    vai para o log."""
    resposta = asaas._get(f"{asaas.base}/pix/addressKeys", params={"status": "ACTIVE"},
                          headers=asaas._cabecalhos, timeout=TIMEOUT)
    if asaas._verificar(resposta, "listar chaves Pix").get("data"):
        return "ja_existia"
    resposta = asaas._post(f"{asaas.base}/pix/addressKeys", json={"type": "EVP"},
                           headers=asaas._cabecalhos, timeout=TIMEOUT)
    asaas._verificar(resposta, "criar chave Pix")
    return "criada"


def token_valido(recebido: str | None, esperado: str) -> bool:
    return bool(esperado) and bool(recebido) and hmac.compare_digest(recebido, esperado)


# ----------------------------------------------------------------------
# Mensagens
# ----------------------------------------------------------------------

def mensagem_link(url: str, settings) -> str:
    return _(
        "💛 *LactAI Plus* — {preco}/mês\n"
        "• {limite} perguntas por mês\n"
        "• Modo família: até 3 pessoas dividem o plano e o histórico do bebê\n\n"
        "Para assinar, toque no link e escolha Pix, cartão ou boleto:\n{url}\n\n"
        "Assim que o pagamento for confirmado, eu te aviso aqui. Para cancelar "
        "quando quiser: *CANCELAR ASSINATURA*. Nos primeiros 7 dias, o mesmo "
        "comando devolve o dinheiro, na hora.\n\n"
        "Renovação, cancelamento e reembolso, em detalhes: {planos}"
    ).format(preco=settings.preco_assinatura, limite=settings.limite_mensal_assinante,
             url=url, planos=idioma.com_idioma(settings.url_planos))


def mensagem_ja_assinante(pago_ate: dt.date) -> str:
    return _(
        "Você já é *LactAI Plus*, com o plano em dia até {data}. 💛 "
        "Para ver o uso do mês, *MEU PLANO*."
    ).format(data=f"{pago_ate:%d/%m/%Y}")


def mensagem_ativado(pago_ate: dt.date, settings) -> str:
    return _(
        "Pagamento confirmado! ✅ Seu *LactAI Plus* está ativo: "
        "{limite} perguntas por mês. Próxima renovação "
        "até {data}. Obrigada! 💛\n\n"
        "Mudou de ideia? Nos próximos 7 dias, mande *CANCELAR ASSINATURA* e eu "
        "devolvo o dinheiro na hora."
    ).format(limite=settings.limite_mensal_assinante, data=f"{pago_ate:%d/%m/%Y}")


MENSAGEM_INDISPONIVEL = N_(
    "Não consegui gerar o link de pagamento agora. 🙈 Tente de novo em alguns "
    "minutos ou escreva para clara@watanabeaitech.com."
)
MENSAGEM_CANCELAMENTO_INDISPONIVEL = N_(
    "Não consegui cancelar agora. 🙈 Tente de novo em alguns minutos ou "
    "escreva para clara@watanabeaitech.com."
)
MENSAGEM_SEM_ASSINATURA = N_("Você não tem assinatura ativa para cancelar.")


def _reais(valor: float | None) -> str:
    return f"R$ {valor:.2f}".replace(".", ",") if valor else _("o valor pago")


def mensagem_opcoes_de_cancelamento(pagamento: dict, pago_ate: dt.date | None, agora) -> str:
    dias = max((agora - pagamento["em"]).days, 0)
    quando = (
        _("hoje") if dias == 0
        else _("há 1 dia") if dias == 1
        else _("há {n} dias").format(n=dias)
    )
    ate = " " + _("(o Plus continua até {data})").format(data=f"{pago_ate:%d/%m}") if pago_ate else ""
    return _(
        "Você pagou o LactAI Plus {quando}, então ainda pode desistir e "
        "receber o dinheiro de volta.\n\n*O que você prefere?*\n"
        "1 – Cancelar e receber {valor} de volta (o Plus termina agora)\n"
        "2 – Só cancelar a renovação{ate}"
    ).format(quando=quando, valor=_reais(pagamento["valor"]), ate=ate)


PRAZOS_DE_DEVOLUCAO = {
    "PIX": N_("O Pix volta para a conta que pagou, normalmente em poucos minutos."),
    "CREDIT_CARD": N_("O estorno aparece na fatura do cartão em até 2 faturas, conforme o banco."),
}


def mensagem_reembolsada(pagamento: dict) -> str:
    prazo = _(PRAZOS_DE_DEVOLUCAO.get(
        pagamento["forma"] or "", N_("O valor volta pelo mesmo meio do pagamento.")
    ))
    return _(
        "Pronto: cancelei a assinatura e devolvi {valor}. ✅ "
        "{prazo}\n\nVocê volta ao plano gratuito agora, sem perder nada do que "
        "está guardado. 💛"
    ).format(valor=_reais(pagamento["valor"]), prazo=prazo)


MENSAGEM_REEMBOLSO_FALHOU = N_(
    "Cancelei a renovação, mas não consegui fazer a devolução automática. 🙈 "
    "Não se preocupe: seu direito ao reembolso está garantido. Escreva para "
    "clara@watanabeaitech.com com o seu número de WhatsApp e devolvemos o valor."
)


def mensagem_cancelada(pago_ate: dt.date | None) -> str:
    vale = (
        " " + _("O que já foi pago vale até {data}.").format(data=f"{pago_ate:%d/%m/%Y}")
        if pago_ate else ""
    )
    return (
        _("Pronto, cancelei a renovação da sua assinatura.") + vale + " "
        + _("Depois disso, você volta ao plano gratuito, sem perder nada do que "
            "está guardado. 💛")
    )


# ----------------------------------------------------------------------
# Serviço: liga o Asaas à memória
# ----------------------------------------------------------------------

def _data(texto) -> dt.date | None:
    try:
        return dt.date.fromisoformat(str(texto)[:10]) if texto else None
    except ValueError:
        return None


class Cobranca:
    def __init__(self, settings, memoria, asaas: Asaas | None = None):
        self.settings = settings
        self.memoria = memoria
        self.asaas = asaas or Asaas(settings)

    @property
    def ligada(self) -> bool:
        return bool(self.settings.asaas_api_key) and self.memoria is not None

    def assinar(self, numero: str, hoje: dt.date) -> str:
        atual = self.memoria.assinatura(numero)
        if atual and atual["plano"] == "plus" and atual["pago_ate"] >= hoje:
            return mensagem_ja_assinante(atual["pago_ate"])
        url = self.memoria.link_de_pagamento(numero)
        if not url:
            try:
                link = self.asaas.criar_link_recorrente()
            except (ErroDoAsaas, requests.RequestException, ValueError) as exc:
                log.error("asaas: não consegui criar o link: %s", exc)
                return _(MENSAGEM_INDISPONIVEL)
            url = link.get("url")
            if not link.get("id") or not url:
                log.error("asaas: link sem id ou url")
                return _(MENSAGEM_INDISPONIVEL)
            self.memoria.guardar_link_de_pagamento(numero, link["id"], url)
            log.info("asaas: link de pagamento criado")
        return mensagem_link(url, self.settings)

    def reembolsavel(self, numero: str, agora: dt.datetime) -> dict | None:
        """O pagamento que ainda pode ser devolvido, se a pessoa tem uma
        assinatura própria ativa no Asaas."""
        if not self.memoria.assinatura_asaas(numero):
            return None
        return self.memoria.pagamento_reembolsavel(numero, agora - ARREPENDIMENTO)

    def opcoes_de_cancelamento(self, numero: str, pagamento: dict, agora) -> str:
        atual = self.memoria.assinatura(numero)
        return mensagem_opcoes_de_cancelamento(
            pagamento, atual["pago_ate"] if atual else None, agora
        )

    def cancelar_e_reembolsar(self, numero: str, pagamento: dict, hoje: dt.date) -> str:
        assinatura_id = self.memoria.assinatura_asaas(numero)
        if assinatura_id:
            try:
                self.asaas.cancelar_assinatura(assinatura_id)
                self.memoria.esquecer_assinatura_asaas(assinatura_id)
            except (ErroDoAsaas, requests.RequestException) as exc:
                log.error("asaas: não consegui cancelar antes do reembolso: %s", exc)
                return _(MENSAGEM_CANCELAMENTO_INDISPONIVEL)
        try:
            self.asaas.reembolsar(pagamento["pagamento_id"])
        except (ErroDoAsaas, requests.RequestException) as exc:
            # Boleto não tem devolução automática no Asaas; e a API pode falhar.
            log.error("asaas: reembolso automático falhou: %s", exc)
            return _(MENSAGEM_REEMBOLSO_FALHOU)
        self.memoria.registrar_reembolso(numero, pagamento["pagamento_id"], hoje)
        log.info("asaas: reembolso feito pelo WhatsApp")
        return mensagem_reembolsada(pagamento)

    def cancelar(self, numero: str) -> str:
        assinatura_id = self.memoria.assinatura_asaas(numero)
        if not assinatura_id:
            return _(MENSAGEM_SEM_ASSINATURA)
        try:
            self.asaas.cancelar_assinatura(assinatura_id)
        except (ErroDoAsaas, requests.RequestException) as exc:
            log.error("asaas: não consegui cancelar: %s", exc)
            return _(MENSAGEM_CANCELAMENTO_INDISPONIVEL)
        self.memoria.esquecer_assinatura_asaas(assinatura_id)
        log.info("asaas: assinatura cancelada a pedido")
        atual = self.memoria.assinatura(numero)
        return mensagem_cancelada(atual["pago_ate"] if atual else None)

    def cancelar_em_silencio(self, numero: str) -> None:
        """Quem apaga tudo não pode continuar sendo cobrado."""
        try:
            assinatura_id = self.memoria.assinatura_asaas(numero)
            if assinatura_id:
                self.asaas.cancelar_assinatura(assinatura_id)
                log.info("asaas: assinatura cancelada junto com a exclusão")
        except Exception as exc:  # noqa: BLE001
            log.error("asaas: falha ao cancelar na exclusão: %s", exc)

    def processar_aviso(self, aviso: dict, hoje: dt.date) -> tuple[str, str] | None:
        """Trata um aviso do Asaas. Devolve (número, mensagem) quando há algo
        a dizer à pessoa no WhatsApp."""
        evento = aviso.get("event", "")
        pagamento = aviso.get("payment") or {}
        pagamento_id = pagamento.get("id")
        if not pagamento_id:
            return None
        link_id, assinatura_id = pagamento.get("paymentLink"), pagamento.get("subscription")

        if evento == "PAYMENT_REFUNDED":
            status = self.memoria.estornar_pagamento(pagamento_id, link_id, assinatura_id, hoje)
            log.info("asaas: estorno %s (%s)", pagamento_id, status)
            return None
        if evento not in EVENTOS_DE_PAGAMENTO:
            return None

        vencimento = _data(pagamento.get("dueDate")) or hoje
        pago_ate = mais_um_mes(max(vencimento, hoje)) + TOLERANCIA
        resultado = self.memoria.aplicar_pagamento(
            pagamento_id, evento, link_id, assinatura_id, pago_ate, hoje,
            pagamento.get("value"), pagamento.get("billingType"),
        )
        log.info("asaas: %s %s (%s)", evento, pagamento_id, resultado["status"])
        # Só a primeira ativação vira mensagem: renovação mensal cai fora da
        # janela de 24 h do WhatsApp e é silenciosa por natureza.
        if resultado["status"] == "novo" and resultado["primeiro"]:
            return resultado["numero"], mensagem_ativado(resultado["pago_ate"], self.settings)
        return None
