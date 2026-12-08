# Mala direta por e-mail

- `email.html`: o e-mail pronto para colar na ferramenta de envio (Brevo,
  Mailchimp, RD Station…), na opção de "colar HTML" ou "código".

**Assunto:** Dúvidas sobre amamentação? O LactAI responde no seu WhatsApp 💛

**Pré-cabeçalho** (já está no HTML): Um assistente de amamentação que responde
a qualquer hora, com base em material do Ministério da Saúde.

## Antes de enviar

1. Troque os dois campos pelo código da sua ferramenta:

   | No arquivo       | Brevo                    | Mailchimp      |
   |------------------|--------------------------|----------------|
   | `{{nome}}`       | `{{ contact.FIRSTNAME }}`| `*\|FNAME\|*`  |
   | `{{descadastro}}`| `{{ unsubscribe }}`      | `*\|UNSUB\|*`  |

2. Envie só para quem autorizou receber (ex.: quem preencheu o formulário
   do piloto). É exigência da LGPD.
3. Mande um teste para você mesma e toque no botão "Começar no WhatsApp".
