"""Idioma da conversa: português, espanhol ou inglês, em tudo.

O teste de catálogo é o que garante que um texto novo não saia em português
para quem escolheu outro idioma: todo `_("...")` e `N_("...")` do código
precisa estar em app/traducoes.py, com os mesmos campos.
"""

import ast
import itertools
import re
from pathlib import Path

import psycopg
import pytest

from app import guardrails, idioma
from app.config import Settings
from app.cripto import Cofre
from app.llm import Answer, instrucao_de_idioma
from app.memoria_persistente import MemoriaPersistente
from app.pipeline import MessagePipeline
from app.traducoes import TRADUCOES
from tests.test_pipeline import FakeChannel, FakeEngine, text_message

NUMERO = "5521981814170"
_ids = itertools.count()


@pytest.fixture(autouse=True)
def volta_ao_portugues():
    yield
    idioma.definir(idioma.PT)


def _textos_marcados() -> list[str]:
    textos = []
    for arquivo in sorted(Path("app").glob("*.py")):
        for no in ast.walk(ast.parse(arquivo.read_text(encoding="utf-8"))):
            if (
                isinstance(no, ast.Call)
                and isinstance(no.func, ast.Name)
                and no.func.id in ("_", "N_")
                and no.args
                and isinstance(no.args[0], ast.Constant)
                and isinstance(no.args[0].value, str)
            ):
                textos.append(no.args[0].value)
    return textos


class TestCatalogo:
    def test_todo_texto_marcado_tem_traducao(self):
        faltando = [t for t in _textos_marcados() if t not in TRADUCOES]
        assert not faltando, f"sem tradução em app/traducoes.py: {faltando[:5]}"

    def test_campos_iguais_nas_tres_linguas(self):
        campos = re.compile(r"\{(\w*)\}")
        for pt, (es, en) in TRADUCOES.items():
            esperado = sorted(campos.findall(pt))
            assert sorted(campos.findall(es)) == esperado, pt
            assert sorted(campos.findall(en)) == esperado, pt

    def test_192_nunca_some_na_traducao(self):
        for pt, (es, en) in TRADUCOES.items():
            if "192" in pt:
                assert "192" in es and "192" in en, pt

    def test_portugues_passa_direto(self):
        idioma.definir(idioma.PT)
        assert guardrails.emergency_message().startswith("⚠️ *Isso pode ser uma emergência.*")
        idioma.definir(idioma.ES)
        assert guardrails.emergency_message().startswith("⚠️ *Esto puede ser una emergencia.*")
        idioma.definir(idioma.EN)
        assert guardrails.emergency_message().startswith("⚠️ *This may be an emergency.*")


class TestDeteccao:
    @pytest.mark.parametrize("texto,esperado", [
        ("hola", idioma.ES),
        ("Hola, tengo una pregunta sobre la lactancia", idioma.ES),
        ("Quiero participar en la fase de pruebas de LactAI PILOTO30", idioma.ES),
        ("hello", idioma.EN),
        ("Hi, my baby won't latch, what should I do?", idioma.EN),
        ("oi", None),
        ("Como faço para o bebê pegar o peito?", None),
        ("Quero participar da fase de testes do LactAI PILOTO30", None),
        ("ok", None),
    ])
    def test_detectar(self, texto, esperado):
        assert idioma.detectar(texto) == esperado

    @pytest.mark.parametrize("texto,esperado", [
        ("ESPAÑOL", idioma.ES), ("espanol", idioma.ES), ("English", idioma.EN),
        ("PORTUGUÊS", idioma.PT), ("idioma", None),
    ])
    def test_pedido(self, texto, esperado):
        assert idioma.pedido_de_idioma(texto) == esperado


class TestSeguranca:
    """Emergência precisa ser reconhecida em qualquer idioma."""

    @pytest.mark.parametrize("texto", [
        "mi bebé no respira", "se puso morado", "está convulsionando",
        "my baby is not breathing", "she turned blue", "he had a seizure",
        "meu bebê não respira",
    ])
    def test_emergencia(self, texto):
        assert guardrails.classify_risk(texto).level == guardrails.EMERGENCY_NOW

    @pytest.mark.parametrize("texto", [
        "mi bebé tiene fiebre desde ayer", "my baby has a fever since yesterday",
        "ella no quiere mamar", "he won't feed since this morning",
    ])
    def test_sinal_de_alerta(self, texto):
        assert guardrails.classify_risk(texto).level == guardrails.REFER_MEDICAL_CARE

    def test_remedio_e_vacina(self):
        assert guardrails.is_medication_question("can I take ibuprofen while breastfeeding?")
        assert guardrails.is_medication_question("¿puedo tomar paracetamol?")
        assert guardrails.is_vaccine_question("which vaccines at 2 months?")
        assert guardrails.is_vaccine_question("¿qué vacunas a los 2 meses?")

    @pytest.mark.parametrize("texto", ["gracias", "hello", "thank you", "buenos días"])
    def test_cumprimento(self, texto):
        assert guardrails.is_small_talk(texto)


class TestModelo:
    def test_instrucao_so_fora_do_portugues(self):
        assert instrucao_de_idioma() == []
        idioma.definir(idioma.ES)
        assert "espanhol" in instrucao_de_idioma()[0]["content"]
        idioma.definir(idioma.EN)
        assert "inglês" in instrucao_de_idioma()[0]["content"]


@pytest.fixture
def memoria(banco):
    return MemoriaPersistente(banco, Cofre("chave-de-teste"))


def montar(memoria, **extra):
    settings = Settings(openai_api_key="k", vector_store_id="vs", memoria_ativa=True, **extra)
    channel = FakeChannel()
    engine = FakeEngine(answer=Answer(text="Answer.", grounded=True, input_tokens=10))
    return MessagePipeline(settings, channel, engine, memoria=memoria), channel, engine


def dizer(pipeline, texto):
    return pipeline.handle(text_message(texto, f"i{next(_ids)}", NUMERO))


class TestConversa:
    def test_hola_recebe_tudo_em_espanhol(self, memoria):
        pipeline, channel, _ = montar(memoria)
        dizer(pipeline, "hola")
        boas_vindas = channel.sent[0][1]
        assert "Soy el asistente educativo" in boas_vindas
        assert "¿Puedo guardar nuestras conversaciones?" in boas_vindas
        assert "Para português, envie *PORTUGUÊS*" in boas_vindas
        assert memoria.idioma(NUMERO) == idioma.ES

    def test_consentimento_registra_o_idioma_lido(self, memoria, banco):
        pipeline, _, _ = montar(memoria)
        dizer(pipeline, "hello")
        dizer(pipeline, "1")
        with psycopg.connect(banco) as con:
            versao = con.execute("SELECT versao_texto FROM consentimentos").fetchone()[0]
        assert versao.endswith("-en")

    def test_comando_troca_e_vale_depois_de_reiniciar(self, memoria):
        pipeline, channel, _ = montar(memoria)
        dizer(pipeline, "oi")
        assert dizer(pipeline, "ENGLISH") == "idioma"
        assert channel.sent[-1][1] == idioma.CONFIRMACAO[idioma.EN]
        # Outro processo (reinício): o idioma vem do banco.
        outro, canal2, _ = montar(memoria)
        dizer(outro, "MY DATA")
        assert "What I have saved about you" in canal2.sent[-1][1] or "I have nothing saved" in canal2.sent[-1][1]

    def test_menu_de_idioma(self, memoria):
        pipeline, channel, _ = montar(memoria)
        dizer(pipeline, "oi")
        assert dizer(pipeline, "IDIOMA") == "menu_de_idioma"
        assert "3 – English" in channel.sent[-1][1]
        assert dizer(pipeline, "2") == "idioma"
        assert memoria.idioma(NUMERO) == idioma.ES

    def test_emergencia_em_ingles_responde_em_ingles(self, memoria):
        pipeline, channel, engine = montar(memoria)
        dizer(pipeline, "hello")
        assert dizer(pipeline, "my baby is not breathing") == "emergencia"
        assert "This may be an emergency" in channel.sent[-1][1]
        assert not engine.calls

    def test_questionario_em_espanhol(self, memoria):
        pipeline, channel, _ = montar(memoria)
        dizer(pipeline, "hola")
        dizer(pipeline, "1")  # puede guardar
        assert "*Tú eres:*" in channel.sent[-1][1]
        dizer(pipeline, "madre")
        assert "¿El bebé ya nació?" in channel.sent[-1][1]

    def test_apagar_apaga_o_idioma(self, memoria):
        pipeline, _, _ = montar(memoria)
        dizer(pipeline, "hola")
        dizer(pipeline, "1")
        dizer(pipeline, "BORRAR")
        dizer(pipeline, "CONFIRMAR")
        assert memoria.idioma(NUMERO) is None


def test_paginas_publicas_no_idioma():
    from fastapi.testclient import TestClient

    import main

    cliente = TestClient(main.app)
    assert "Política de Privacidad" in cliente.get("/privacidade?idioma=es").text
    assert "Privacy Policy" in cliente.get("/privacidade?idioma=en").text
    assert "Política de Privacidade" in cliente.get("/privacidade").text
    assert "Planes y pago" in cliente.get("/planos?idioma=es").text
    assert "Plans and payment" in cliente.get("/planos?idioma=en").text
    assert "Planos e pagamento" in cliente.get("/planos?idioma=xx").text
