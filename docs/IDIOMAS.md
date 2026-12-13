# Idiomas: português, espanhol e inglês

Cada pessoa conversa com o LactAI em um idioma. Português é o padrão.

## Como o idioma é escolhido

- **Automático no primeiro contato:** quem chega escrevendo em espanhol ou inglês
  ("hola", "hello", ou o texto do convite nesses idiomas) já recebe as
  boas-vindas, o consentimento e o resto nesse idioma (`app/idioma.py`,
  `detectar`). Na dúvida, fica o português.
- **Por comando, a qualquer momento:** `ESPAÑOL`, `ENGLISH` ou `PORTUGUÊS`
  trocam direto; `IDIOMA` (ou `LANGUAGE`) mostra um menu 1/2/3.
- As boas-vindas sempre terminam com uma linha nos outros dois idiomas.
- A escolha fica guardada (tabela `preferencias`, migração 0011) e vale depois
  de reinícios. `APAGAR` apaga também o idioma.

## O que muda de idioma

- **Todos os textos fixos:** boas-vindas, consentimento (LGPD), questionário,
  planos, pagamento, reembolso, família, caderneta, lembretes, limites.
  Ficam em `app/traducoes.py`. Texto novo no código vai dentro de `_("...")`
  (ou `N_("...")` quando é constante); o teste `tests/test_idioma.py` falha
  se faltar a tradução.
- **As respostas da IA:** o material continua o mesmo (em português); o modelo
  recebe a instrução de responder no idioma da pessoa, sem mudar informação.
- **Comandos:** valem nas três línguas (ex.: `APAGAR` / `BORRAR` / `DELETE`,
  `ASSINAR` / `SUSCRIBIR` / `SUBSCRIBE`, `DICAS` / `CONSEJOS` / `TIPS`).
- **Triagem de segurança:** emergência, sinais de alerta, remédio e vacina são
  reconhecidos em espanhol e inglês também.
- **Páginas públicas:** `/privacidade?idioma=es|en` e `/planos?idioma=es|en`.
  Os links das mensagens já apontam para a versão certa.
- **Prova de consentimento:** a versão gravada leva o idioma lido
  (`memoria-v2-es`, `memoria-v2-en`).

## Lembretes de vacina

O modelo de mensagem `lembrete_vacina_mesversario` precisa ser aprovado na Meta
também em **espanhol (es)** e **inglês (en_US)**, com o mesmo nome e os mesmos
dois campos (bebê, idade). Sugestões de texto:

- es: "Hola! Hoy {{1}} cumple {{2}}. Según el calendario del SUS, hay vacuna
  prevista para esta edad. Confirma en la UBS o con el pediatra. Para dejar de
  recibir: DETENER RECORDATORIOS"
- en: "Hi! Today {{1}} turns {{2}}. According to the SUS schedule, a vaccine is
  due at this age. Check at the UBS or with the pediatrician. To stop receiving
  these: STOP REMINDERS"
