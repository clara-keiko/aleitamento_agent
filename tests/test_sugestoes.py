import datetime as dt

from app.sugestoes import mensagem_de_sugestoes

HOJE = dt.date(2026, 12, 8)


def test_bebe_pequeno():
    texto = mensagem_de_sugestoes({"bebes": [{"nascimento": dt.date(2026, 10, 1)}]}, HOJE)
    assert "Quantas vezes por dia o bebê deve mamar?" in texto


def test_bebe_de_seis_meses_ou_mais():
    texto = mensagem_de_sugestoes({"bebes": [{"nascimento": dt.date(2026, 6, 8)}]}, HOJE)
    assert "Até quando é recomendado amamentar?" in texto


def test_vale_o_bebe_mais_novo():
    bebes = [{"nascimento": dt.date(2024, 1, 1)}, {"nascimento": dt.date(2026, 11, 1)}]
    assert "Quantas vezes" in mensagem_de_sugestoes({"bebes": bebes}, HOJE)


def test_gestante_e_sem_perfil():
    assert "para a gestação" in mensagem_de_sugestoes({"gestante": True, "bebes": []}, HOJE)
    sem = mensagem_de_sugestoes(None, HOJE)
    assert "Ideias do que me perguntar:" in sem and "foto" in sem


def test_sem_audio():
    assert "áudio" not in mensagem_de_sugestoes(None, HOJE, audio=False)
