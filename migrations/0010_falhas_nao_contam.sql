-- Em 11-13/12/2026 a OpenAI desativou o gpt-5-mini e toda pergunta falhou
-- sem gastar token, mas a falha contou no limite do plano. Daqui em diante
-- falha sem token não é registrada (app/pipeline.py); aqui saem as que já
-- foram, para devolver as perguntas a quem perdeu.
DELETE FROM uso_do_modelo
 WHERE tokens_entrada = 0 AND tokens_saida = 0
   AND criado_em >= '2026-12-10';
