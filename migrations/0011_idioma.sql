-- Idioma escolhido por pessoa (português, espanhol ou inglês). Não é dado
-- de saúde; fica para a conversa continuar no idioma certo depois de um
-- reinício. Sai junto com o APAGAR.
CREATE TABLE preferencias (
  telefone_hash text PRIMARY KEY,
  idioma        text NOT NULL CHECK (idioma IN ('pt', 'es', 'en')),
  atualizado_em timestamptz NOT NULL DEFAULT now()
);
