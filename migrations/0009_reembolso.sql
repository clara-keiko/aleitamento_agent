-- Reembolso pelo WhatsApp: nos 7 dias de arrependimento, CANCELAR
-- ASSINATURA devolve o primeiro pagamento sem e-mail nem espera. Para isso,
-- cada pagamento processado guarda de quem é, quanto, como foi pago e se já
-- foi devolvido.
ALTER TABLE pagamentos_processados
  ADD COLUMN telefone_hash text,
  ADD COLUMN valor numeric(10, 2),
  ADD COLUMN forma text,
  ADD COLUMN primeiro boolean NOT NULL DEFAULT false,
  ADD COLUMN reembolsado_em timestamptz;
CREATE INDEX pagamentos_por_pessoa ON pagamentos_processados (telefone_hash, processado_em);
