"""Traduções dos textos fixos: português -> (espanhol, inglês).

Gerado a partir dos `_("...")` e `N_("...")` do código; o teste
tests/test_idioma.py garante que nenhum texto fique sem tradução e que os
campos ({n}, {data}...) sejam os mesmos nas três línguas.
"""

TRADUCOES: dict[str, tuple[str, str]] = {
    'Tudo bem, não anotei nada. Você pode mandar outra foto — de frente, com boa luz, uma página por vez — ou me dizer as vacinas por texto.': (
        'Está bien, no anoté nada. Puedes enviar otra foto —de frente, con buena luz, una página a la vez— o decirme las vacunas por texto.',
        "All right, I didn't record anything. You can send another photo —straight on, in good light, one page at a time— or tell me the vaccines in a message.",
    ),
    'Por enquanto, em fotos, eu só consigo ler a *página de vacinas da caderneta* da criança. Não avalio fotos do bebê, da pele ou do peito: se for algo sobre a saúde de vocês, me conte por texto — e, se for urgente, procure atendimento ou ligue *192*.': (
        'Por ahora, en fotos, solo puedo leer la *página de vacunas de la libreta* (Caderneta) del niño. No evalúo fotos del bebé, de la piel ni del pecho: si es algo sobre la salud de ustedes, cuéntamelo por texto y, si es urgente, busca atención o llama al *192*.',
        "For now, in photos, I can only read the *vaccine page of the child's health booklet* (Caderneta). I don't assess photos of the baby, skin or breast: if it's about your health, tell me in a message and, if it's urgent, seek care or call *192*.",
    ),
    'Não consegui ler as vacinas com segurança nesta foto. 🙈 Tente de novo: de frente, com boa luz, sem reflexo, uma página por vez.': (
        'No pude leer las vacunas con seguridad en esta foto. 🙈 Inténtalo de nuevo: de frente, con buena luz, sin reflejos, una página a la vez.',
        "I couldn't read the vaccines reliably in this photo. 🙈 Please try again: straight on, in good light, no glare, one page at a time.",
    ),
    'Consigo ler a página de vacinas da caderneta e anotar no histórico do bebê — mas, para guardar, preciso da sua autorização. Mande *GUARDAR* para ver como funciona.': (
        'Puedo leer la página de vacunas de la libreta y anotarlas en el historial del bebé, pero para guardarlas necesito tu autorización. Envía *GUARDAR* para ver cómo funciona.',
        "I can read the vaccine page of the booklet and record it in the baby's history, but to save it I need your permission. Send *SAVE* to see how it works.",
    ),
    'Para anotar as vacinas, primeiro preciso saber a data de nascimento do bebê. Mande *PERFIL* para responder rapidinho, e depois me mande a foto de novo.': (
        'Para anotar las vacunas, primero necesito saber la fecha de nacimiento del bebé. Envía *PERFIL* para responder rapidito y después mándame la foto otra vez.',
        "To record the vaccines, I first need the baby's date of birth. Send *PROFILE* to answer a few quick questions, then send me the photo again.",
    ),
    'Não consegui abrir a foto. 🙈 Pode mandar de novo?': (
        'No pude abrir la foto. 🙈 ¿Puedes enviarla de nuevo?',
        "I couldn't open the photo. 🙈 Could you send it again?",
    ),
    '📒 *Encontrei estas vacinas na foto:*': (
        '📒 *Encontré estas vacunas en la foto:*',
        '📒 *I found these vaccines in the photo:*',
    ),
    'Anotado! ✅ 1 vacina no histórico do bebê.': (
        '¡Anotado! ✅ 1 vacuna en el historial del bebé.',
        "Recorded! ✅ 1 vaccine in the baby's history.",
    ),
    'Se tiver mais páginas com vacinas, pode mandar a foto de cada uma. Para ver o que guardei, *MEUS DADOS*.': (
        'Si tienes más páginas con vacunas, puedes enviar la foto de cada una. Para ver lo que guardé, *MIS DATOS*.',
        'If you have more pages with vaccines, you can send a photo of each one. To see what I saved, *MY DATA*.',
    ),
    '*Está certo?*\n1 – Sim, pode anotar\n2 – Tem erro, não anote\n\n_Leitura de foto pode errar. Confira sempre a caderneta com a UBS ou o pediatra._': (
        '*¿Está bien?*\n1 – Sí, puedes anotar\n2 – Hay un error, no anotes\n\n_La lectura de fotos puede fallar. Confirma siempre la libreta en la UBS (puesto de salud) o con el pediatra._',
        "*Is this right?*\n1 – Yes, record it\n2 – There's a mistake, don't record\n\n_Reading photos can go wrong. Always check the booklet at the UBS (public health clinic) or with the pediatrician._",
    ),
    'Anotado! ✅ {n} vacinas no histórico do bebê.': (
        '¡Anotado! ✅ {n} vacunas en el historial del bebé.',
        "Recorded! ✅ {n} vaccines in the baby's history.",
    ),
    '(1 já estava anotada.)': (
        '(1 ya estaba anotada.)',
        '(1 was already recorded.)',
    ),
    'Não consegui ler a data de: {nomes}. Essas eu não vou anotar.': (
        'No pude leer la fecha de: {nomes}. Esas no las voy a anotar.',
        "I couldn't read the date of: {nomes}. I won't record those.",
    ),
    '({n} já estavam anotadas.)': (
        '({n} ya estaban anotadas.)',
        '({n} were already recorded.)',
    ),
    'O modo família faz parte do *LactAI Plus*: até 3 pessoas dividem o plano, o histórico do bebê e os lembretes. Mande *MEU PLANO* para ver o seu.': (
        'El modo familia es parte de *LactAI Plus*: hasta 3 personas comparten el plan, el historial del bebé y los recordatorios. Envía *MI PLAN* para ver el tuyo.',
        "Family mode is part of *LactAI Plus*: up to 3 people share the plan, the baby's history and the reminders. Send *MY PLAN* to see yours.",
    ),
    'Para compartilhar o histórico do bebê com a família, primeiro preciso da sua autorização para guardar os dados. Mande *GUARDAR* para ver como funciona.': (
        'Para compartir el historial del bebé con la familia, primero necesito tu autorización para guardar los datos. Envía *GUARDAR* para ver cómo funciona.',
        "To share the baby's history with your family, I first need your permission to save the data. Send *SAVE* to see how it works.",
    ),
    'Sua família já tem 3 pessoas, o máximo do plano.': (
        'Tu familia ya tiene 3 personas, el máximo del plan.',
        "Your family already has 3 people, the plan's maximum.",
    ),
    'Tudo bem, não gerei convite.': (
        'Está bien, no generé invitación.',
        "All right, I didn't create an invitation.",
    ),
    'Pronto, essa pessoa não faz mais parte da sua família.': (
        'Listo, esa persona ya no forma parte de tu familia.',
        'Done, that person is no longer part of your family.',
    ),
    'Não achei ninguém da sua família com esse final de número. Mande *FAMÍLIA* para ver quem está nela.': (
        'No encontré a nadie de tu familia con ese final de número. Envía *FAMILIA* para ver quién está en ella.',
        "I couldn't find anyone in your family with that number ending. Send *FAMILY* to see who's in it.",
    ),
    '👨\u200d👩\u200d👧 *Convite para a família no LactAI*\n\nAlguém convidou você para usar o LactAI Plus dessa pessoa. Antes de aceitar, veja como funciona:\n\n*Você vai:*\n• ver e poder atualizar o perfil e o histórico do bebê da família (idade, peso, altura, alimentação e vacinas). Informações de saúde, que ficam guardadas e protegidas;\n• usar as perguntas do plano de quem convidou — o limite do mês é dividido entre a família;\n• receber os lembretes de vacina do bebê (para parar: *PARAR LEMBRETES*).\n\n*Continua só seu:* as suas conversas comigo. Ninguém da família vê o que você me pergunta.\n\nPara sair da família quando quiser: *SAIR DA FAMÍLIA*.\n\n*1* – Entrar na família\n*2* – Não quero': (
        '👨\u200d👩\u200d👧 *Invitación a la familia en LactAI*\n\nAlguien te invitó a usar su LactAI Plus. Antes de aceptar, mira cómo funciona:\n\n*Vas a:*\n• ver y poder actualizar el perfil y el historial del bebé de la familia (edad, peso, talla, alimentación y vacunas). Es información de salud, que queda guardada y protegida;\n• usar las preguntas del plan de quien te invitó: el límite del mes se comparte entre la familia;\n• recibir los recordatorios de vacunas del bebé (para detenerlos: *DETENER RECORDATORIOS*).\n\n*Sigue siendo solo tuyo:* tus conversaciones conmigo. Nadie de la familia ve lo que me preguntas.\n\nPara salir de la familia cuando quieras: *SALIR DE LA FAMILIA*.\n\n*1* – Entrar a la familia\n*2* – No quiero',
        "👨\u200d👩\u200d👧 *Family invitation on LactAI*\n\nSomeone invited you to use their LactAI Plus. Before accepting, here's how it works:\n\n*You will:*\n• see and be able to update the family baby's profile and history (age, weight, length, feeding and vaccines). This is health information, kept saved and protected;\n• use the questions of the inviter's plan: the monthly limit is shared by the family;\n• receive the baby's vaccine reminders (to stop: *STOP REMINDERS*).\n\n*Still only yours:* your conversations with me. No one in the family sees what you ask me.\n\nTo leave the family at any time: *LEAVE FAMILY*.\n\n*1* – Join the family\n*2* – No, thanks",
    ),
    'Pronto, você entrou na família! 💛 Já vejo o perfil do bebê e uso o histórico dele nas respostas.': (
        '¡Listo, entraste a la familia! 💛 Ya veo el perfil del bebé y uso su historial en las respuestas.',
        "Done, you've joined the family! 💛 I can now see the baby's profile and use their history in my answers.",
    ),
    'Tudo bem, você não entrou na família.': (
        'Está bien, no entraste a la familia.',
        "All right, you didn't join the family.",
    ),
    'Pronto, você saiu da família. Suas conversas continuam como estavam; o histórico do bebê e o plano da família não aparecem mais para você.': (
        'Listo, saliste de la familia. Tus conversaciones siguen como estaban; el historial del bebé y el plan de la familia ya no aparecen para ti.',
        "Done, you left the family. Your conversations stay as they were; the baby's history and the family plan no longer show up for you.",
    ),
    'Você não faz parte de nenhuma família no LactAI.': (
        'No formas parte de ninguna familia en LactAI.',
        "You're not part of any family on LactAI.",
    ),
    'Esse convite não existe. Confira o link com quem te convidou.': (
        'Esa invitación no existe. Confirma el enlace con quien te invitó.',
        "That invitation doesn't exist. Check the link with the person who invited you.",
    ),
    'Esse convite venceu (eles valem 7 dias). Peça um novo a quem te convidou.': (
        'Esa invitación venció (duran 7 días). Pide una nueva a quien te invitó.',
        'That invitation has expired (they last 7 days). Ask the person who invited you for a new one.',
    ),
    'Esse convite já foi usado. Cada link vale para uma pessoa — peça um novo.': (
        'Esa invitación ya se usó. Cada enlace sirve para una persona: pide uno nuevo.',
        'That invitation was already used. Each link works for one person: ask for a new one.',
    ),
    'Essa família já está completa (3 pessoas).': (
        'Esa familia ya está completa (3 personas).',
        'That family is already full (3 people).',
    ),
    'Esse é o seu próprio convite: mande o link para a pessoa que você quer convidar.': (
        'Esta es tu propia invitación: envía el enlace a la persona que quieres invitar.',
        'This is your own invitation: send the link to the person you want to invite.',
    ),
    'Você já faz parte de uma família no LactAI. Para entrar em outra, primeiro mande *SAIR DA FAMÍLIA*.': (
        'Ya formas parte de una familia en LactAI. Para entrar a otra, primero envía *SALIR DE LA FAMILIA*.',
        "You're already part of a family on LactAI. To join another one, first send *LEAVE FAMILY*.",
    ),
    'Você faz parte de uma família no LactAI: vê o histórico do bebê e usa o plano de quem te convidou. Para sair, mande *SAIR DA FAMÍLIA*.': (
        'Formas parte de una familia en LactAI: ves el historial del bebé y usas el plan de quien te invitó. Para salir, envía *SALIR DE LA FAMILIA*.',
        "You're part of a family on LactAI: you see the baby's history and use the plan of the person who invited you. To leave, send *LEAVE FAMILY*.",
    ),
    'Ainda cabe *1*.': (
        'Queda lugar para *1*.',
        "There's room for *1* more.",
    ),
    '*Quem você convidar vai:*\n• ver e atualizar o perfil e o histórico do bebê (idade, peso, altura, alimentação e vacinas);\n• usar as perguntas do seu plano — o limite do mês é um só para todos;\n• receber os lembretes de vacina.\n\n*Continua só seu:* as suas conversas comigo. Ninguém da família vê o que você me pergunta, nem você vê as conversas deles.\n\nVocê pode remover alguém quando quiser.\n\n*1* – Gerar convite\n*2* – Agora não': (
        '*Quien invites va a:*\n• ver y actualizar el perfil y el historial del bebé (edad, peso, talla, alimentación y vacunas);\n• usar las preguntas de tu plan: el límite del mes es uno solo para todos;\n• recibir los recordatorios de vacunas.\n\n*Sigue siendo solo tuyo:* tus conversaciones conmigo. Nadie de la familia ve lo que me preguntas, ni tú ves las conversaciones de ellos.\n\nPuedes quitar a alguien cuando quieras.\n\n*1* – Generar invitación\n*2* – Ahora no',
        "*The person you invite will:*\n• see and update the baby's profile and history (age, weight, length, feeding and vaccines);\n• use your plan's questions: the monthly limit is shared by everyone;\n• receive the vaccine reminders.\n\n*Still only yours:* your conversations with me. No one in the family sees what you ask me, and you don't see theirs.\n\nYou can remove someone whenever you want.\n\n*1* – Create invitation\n*2* – Not now",
    ),
    'Ninguém entrou na sua família ainda.': (
        'Nadie ha entrado a tu familia todavía.',
        'No one has joined your family yet.',
    ),
    'Pronto! Mande este link para a pessoa que você quer convidar:\n\n{link}\n\nEle vale por *7 dias* e para *uma pessoa*. Ela vai ver tudo o que vai ser compartilhado antes de aceitar.': (
        '¡Listo! Envía este enlace a la persona que quieres invitar:\n\n{link}\n\nVale por *7 días* y para *una persona*. Ella verá todo lo que se va a compartir antes de aceptar.',
        "Done! Send this link to the person you want to invite:\n\n{link}\n\nIt's valid for *7 days* and for *one person*. They'll see everything that will be shared before accepting.",
    ),
    '*Na sua família:*\n{linhas}\n\nPara remover alguém, mande *REMOVER* e os 4 últimos números (ex.: REMOVER {final}).': (
        '*En tu familia:*\n{linhas}\n\nPara quitar a alguien, envía *QUITAR* y los 4 últimos números (ej.: QUITAR {final}).',
        '*In your family:*\n{linhas}\n\nTo remove someone, send *REMOVE* and the last 4 digits (e.g.: REMOVE {final}).',
    ),
    'Quero entrar na família no LactAI {codigo}': (
        'Quiero entrar a la familia en LactAI {codigo}',
        'I want to join the family on LactAI {codigo}',
    ),
    'Ainda cabem *{n}*.': (
        'Queda lugar para *{n}*.',
        "There's room for *{n}* more.",
    ),
    '• número terminado em {final}': (
        '• número terminado en {final}',
        '• number ending in {final}',
    ),
    '👨\u200d👩\u200d👧 *Modo família*': (
        '👨\u200d👩\u200d👧 *Modo familia*',
        '👨\u200d👩\u200d👧 *Family mode*',
    ),
    'Você pode convidar até {n} pessoas para usar o seu LactAI Plus.': (
        'Puedes invitar hasta {n} personas a usar tu LactAI Plus.',
        'You can invite up to {n} people to use your LactAI Plus.',
    ),
    'Não consegui consultar os calendários oficiais agora. 🙈 Você pode ver direto nos sites:\n• SUS (gratuito): https://www.gov.br/saude/pt-br/vacinacao/calendario\n• Rede particular (SBIm): https://sbim.org.br\n\nE confira a caderneta na UBS ou com o pediatra.': (
        'No pude consultar los calendarios oficiales ahora. 🙈 Puedes verlos directamente en los sitios:\n• SUS (gratuito): https://www.gov.br/saude/pt-br/vacinacao/calendario\n• Red privada (SBIm): https://sbim.org.br\n\nY confirma la libreta en la UBS (puesto de salud) o con el pediatra.',
        "I couldn't check the official schedules right now. 🙈 You can see them directly on the websites:\n• SUS (free public system): https://www.gov.br/saude/pt-br/vacinacao/calendario\n• Private clinics (SBIm): https://sbim.org.br\n\nAnd check the booklet at the UBS (public health clinic) or with the pediatrician.",
    ),
    '⚠️ *Isso pode ser uma emergência.*\n\nProcure atendimento médico agora. Ligue *192* (SAMU) ou vá ao pronto-socorro mais próximo.\n\nNão consigo avaliar sinais de gravidade por mensagem.': (
        '⚠️ *Esto puede ser una emergencia.*\n\nBusca atención médica ahora. Llama al *192* (SAMU) o ve a la sala de urgencias más cercana.\n\nNo puedo evaluar señales de gravedad por mensaje.',
        "⚠️ *This may be an emergency.*\n\nSeek medical care now. Call *192* (SAMU ambulance) or go to the nearest emergency room.\n\nI can't assess warning signs by message.",
    ),
    'O que você descreveu pode ser um sinal de alerta, e isso precisa ser avaliado por um profissional — não dá para checar isso por mensagem.\n\nProcure a *UBS*, o pediatra ou o pronto-atendimento hoje. Se aparecer dificuldade para respirar, sonolência fora do comum, recusa em mamar ou piora rápida, vá ao pronto-socorro imediatamente ou ligue *192*.': (
        'Lo que describiste puede ser una señal de alerta, y necesita ser evaluado por un profesional: no se puede revisar por mensaje.\n\nBusca la *UBS* (puesto de salud), al pediatra o un servicio de urgencias hoy. Si aparece dificultad para respirar, somnolencia fuera de lo común, rechazo a mamar o un empeoramiento rápido, ve a urgencias inmediatamente o llama al *192*.',
        "What you described may be a warning sign, and it needs to be assessed by a professional: it can't be checked by message.\n\nGo to the *UBS* (public health clinic), the pediatrician or an urgent care service today. If there's difficulty breathing, unusual drowsiness, refusal to feed or rapid worsening, go to the emergency room immediately or call *192*.",
    ),
    '\n\n⚠️ Isso vale como informação geral. Se estiver acontecendo com você ou com o bebê agora, procure avaliação de um profissional de saúde.': (
        '\n\n⚠️ Esto es información general. Si te está pasando a ti o al bebé ahora, busca la evaluación de un profesional de salud.',
        "\n\n⚠️ This is general information. If it's happening to you or the baby right now, get assessed by a health professional.",
    ),
    '\n\n💊 Para conferir se um medicamento é compatível com a amamentação, consulte também o *e-Lactancia* (www.e-lactancia.org), referência gratuita mantida por especialistas, em espanhol e inglês. Antes de tomar qualquer remédio, confirme com seu médico.': (
        '\n\n💊 Para confirmar si un medicamento es compatible con la lactancia, consulta también *e-Lactancia* (www.e-lactancia.org), referencia gratuita mantenida por especialistas. Antes de tomar cualquier medicamento, confírmalo con tu médico.',
        '\n\n💊 To check whether a medicine is compatible with breastfeeding, also see *e-Lactancia* (www.e-lactancia.org), a free reference maintained by specialists. Before taking any medicine, confirm with your doctor.',
    ),
    'Oi! Estou por aqui. 💙\n\nPode perguntar sobre amamentação, pega, produção de leite, sono do bebê, doação de leite ou cuidados do dia a dia.': (
        '¡Hola! Aquí estoy. 💙\n\nPuedes preguntar sobre lactancia, agarre, producción de leche, sueño del bebé, donación de leche o cuidados del día a día.',
        "Hi! I'm here. 💙\n\nYou can ask about breastfeeding, latch, milk supply, baby sleep, milk donation or everyday care.",
    ),
    'Só consigo ajudar com dúvidas de *amamentação e cuidados com o bebê*, usando o material educativo da nossa base.\n\nNão encontrei essa resposta no material. Pode reformular a pergunta, ou levar essa dúvida ao seu profissional de saúde?': (
        'Solo puedo ayudar con dudas de *lactancia y cuidados del bebé*, usando el material educativo de nuestra base.\n\nNo encontré esa respuesta en el material. ¿Puedes reformular la pregunta o llevar esa duda a tu profesional de salud?',
        "I can only help with questions about *breastfeeding and baby care*, using the educational material in our library.\n\nI didn't find that answer in the material. Could you rephrase the question, or take it to your health professional?",
    ),
    'Por enquanto entendo *mensagens de texto e áudio* — e, para quem autorizou guardar, *fotos da página de vacinas da caderneta*. Pode me contar sua dúvida por escrito ou mandar um áudio curto?': (
        'Por ahora entiendo *mensajes de texto y audio* y, para quien autorizó guardar, *fotos de la página de vacunas de la libreta*. ¿Puedes contarme tu duda por escrito o enviar un audio corto?',
        "For now I understand *text and voice messages* and, for those who allowed saving, *photos of the booklet's vaccine page*. Could you tell me your question in writing or send a short voice message?",
    ),
    'Recebi várias mensagens seguidas e preciso de uma pausa curta. Tente de novo em alguns minutos.\n\nSe for urgente, procure atendimento médico ou ligue *192*.': (
        'Recibí varios mensajes seguidos y necesito una pausa corta. Inténtalo de nuevo en unos minutos.\n\nSi es urgente, busca atención médica o llama al *192*.',
        "I got several messages in a row and need a short pause. Please try again in a few minutes.\n\nIf it's urgent, seek medical care or call *192*.",
    ),
    'Pronto, apaguei o histórico desta conversa. É só mandar uma mensagem quando quiser retomar. Cuide-se! 💙': (
        'Listo, borré el historial de esta conversación. Solo envía un mensaje cuando quieras retomar. ¡Cuídate! 💙',
        'Done, I erased the history of this conversation. Just send a message whenever you want to pick up again. Take care! 💙',
    ),
    '📅 *Quer que eu te avise das vacinas?*\n\nNo dia do mesversário em que houver vacina prevista no calendário do SUS, eu te mando uma mensagem. Para isso, guardo o seu número, protegido. Para parar, é só mandar *PARAR LEMBRETES*.\n\n*1* – Quero\n*2* – Não precisa': (
        '📅 *¿Quieres que te avise de las vacunas?*\n\nEl día del cumplemés en que haya una vacuna prevista en el calendario del SUS, te envío un mensaje. Para eso, guardo tu número, protegido. Para detenerlo, solo envía *DETENER RECORDATORIOS*.\n\n*1* – Sí, quiero\n*2* – No hace falta',
        "📅 *Want me to remind you about vaccines?*\n\nOn the monthly birthday when a vaccine is due in the SUS schedule, I'll send you a message. For that, I save your number, protected. To stop, just send *STOP REMINDERS*.\n\n*1* – Yes, please\n*2* – No need",
    ),
    'Combinado! 📅 No mesversário em que houver vacina prevista, eu te aviso. Para parar, mande *PARAR LEMBRETES*.': (
        '¡De acuerdo! 📅 En el cumplemés en que haya vacuna prevista, te aviso. Para detenerlo, envía *DETENER RECORDATORIOS*.',
        "Deal! 📅 On the monthly birthday when a vaccine is due, I'll let you know. To stop, send *STOP REMINDERS*.",
    ),
    'Tudo bem, sem lembretes. Se mudar de ideia, mande *LEMBRETES*.': (
        'Está bien, sin recordatorios. Si cambias de idea, envía *RECORDATORIOS*.',
        'All right, no reminders. If you change your mind, send *REMINDERS*.',
    ),
    'Pronto, não mando mais lembretes de vacina, e apaguei o seu número que estava guardado para isso. Se quiser de volta, mande *LEMBRETES*.': (
        'Listo, ya no envío recordatorios de vacunas, y borré tu número que estaba guardado para eso. Si los quieres de nuevo, envía *RECORDATORIOS*.',
        "Done, I'll no longer send vaccine reminders, and I erased the number I had saved for that. If you want them back, send *REMINDERS*.",
    ),
    'Consigo te avisar das vacinas no mesversário — mas, para isso, preciso guardar a data de nascimento do bebê, e isso pede a sua autorização. Mande *GUARDAR* para ver como funciona.': (
        'Puedo avisarte de las vacunas en el cumplemés, pero para eso necesito guardar la fecha de nacimiento del bebé, y eso requiere tu autorización. Envía *GUARDAR* para ver cómo funciona.',
        "I can remind you about vaccines on the monthly birthday, but for that I need to save the baby's date of birth, which requires your permission. Send *SAVE* to see how it works.",
    ),
    'Para eu te avisar das vacinas, preciso saber a data de nascimento do bebê. Mande *PERFIL* para responder rapidinho.': (
        'Para avisarte de las vacunas, necesito saber la fecha de nacimiento del bebé. Envía *PERFIL* para responder rapidito.',
        "To remind you about vaccines, I need the baby's date of birth. Send *PROFILE* to answer a few quick questions.",
    ),
    'Já estou guardando nossas conversas. 💛 Para ver o que guardei, mande *MEUS DADOS*. Para apagar tudo, *APAGAR*.': (
        'Ya estoy guardando nuestras conversaciones. 💛 Para ver lo que guardé, envía *MIS DATOS*. Para borrar todo, *BORRAR*.',
        "I'm already saving our conversations. 💛 To see what I saved, send *MY DATA*. To delete everything, *DELETE*.",
    ),
    'Combinado! A partir de agora eu lembro das nossas conversas. 💛\n\nPara ver o que guardei, mande *MEUS DADOS*. Para apagar tudo, *APAGAR*.': (
        '¡De acuerdo! A partir de ahora recuerdo nuestras conversaciones. 💛\n\nPara ver lo que guardé, envía *MIS DATOS*. Para borrar todo, *BORRAR*.',
        "Deal! From now on I'll remember our conversations. 💛\n\nTo see what I saved, send *MY DATA*. To delete everything, *DELETE*.",
    ),
    'Tudo bem, não vou guardar nada. Continuo respondendo suas dúvidas normalmente. Se mudar de ideia, é só mandar *GUARDAR*.': (
        'Está bien, no voy a guardar nada. Sigo respondiendo tus dudas normalmente. Si cambias de idea, solo envía *GUARDAR*.',
        "All right, I won't save anything. I'll keep answering your questions as usual. If you change your mind, just send *SAVE*.",
    ),
    'Tem certeza? Isso apaga *tudo* o que eu guardei — nossas conversas e as informações do bebê — e não pode ser desfeito.\n\nPara confirmar, mande *CONFIRMAR*. Se mudou de ideia, é só continuar conversando normalmente.': (
        '¿Estás segura? Esto borra *todo* lo que guardé —nuestras conversaciones y la información del bebé— y no se puede deshacer.\n\nPara confirmar, envía *CONFIRMAR*. Si cambiaste de idea, solo sigue conversando normalmente.',
        "Are you sure? This deletes *everything* I saved —our conversations and the baby's information— and can't be undone.\n\nTo confirm, send *CONFIRM*. If you changed your mind, just keep chatting as usual.",
    ),
    'Pronto, apaguei tudo o que estava guardado sobre você e o bebê. Se quiser voltar, é só mandar uma mensagem. Cuide-se! 💙': (
        'Listo, borré todo lo que estaba guardado sobre ti y el bebé. Si quieres volver, solo envía un mensaje. ¡Cuídate! 💙',
        'Done, I deleted everything I had saved about you and the baby. If you want to come back, just send a message. Take care! 💙',
    ),
    'Você já faz parte da fase de testes. É só mandar a sua dúvida. 😊': (
        'Ya formas parte de la fase de pruebas. Solo envía tu duda. 😊',
        "You're already part of the testing phase. Just send your question. 😊",
    ),
    'As vagas deste convite para a fase de testes já foram preenchidas. Se você acha que deveria participar, fale com quem te enviou o link.\n\nEm caso de emergência com o bebê, ligue *192*.': (
        'Los cupos de esta invitación para la fase de pruebas ya se llenaron. Si crees que deberías participar, habla con quien te envió el enlace.\n\nEn caso de emergencia con el bebé, llama al *192*.',
        'The spots for this testing-phase invitation are already full. If you think you should take part, talk to whoever sent you the link.\n\nIn an emergency with the baby, call *192*.',
    ),
    'Oi! O LactAI está numa *fase de testes fechada*, só para quem recebeu convite. Se você recebeu um link de convite, toque nele para entrar.\n\nEm caso de emergência com o bebê, ligue *192*.': (
        '¡Hola! LactAI está en una *fase de pruebas cerrada*, solo para quien recibió invitación. Si recibiste un enlace de invitación, tócalo para entrar.\n\nEn caso de emergencia con el bebé, llama al *192*.',
        'Hi! LactAI is in a *closed testing phase*, only for people who were invited. If you received an invitation link, tap it to join.\n\nIn an emergency with the baby, call *192*.',
    ),
    'O LactAI atingiu o limite de uso da fase de testes por enquanto, e não consegue responder novas perguntas agora.\n\nSe for uma situação urgente com o bebê, procure atendimento ou ligue *192*.': (
        'LactAI alcanzó el límite de uso de la fase de pruebas por ahora y no puede responder nuevas preguntas en este momento.\n\nSi es una situación urgente con el bebé, busca atención o llama al *192*.',
        "LactAI has reached the testing phase's usage limit for now and can't answer new questions at the moment.\n\nIf it's urgent with the baby, seek care or call *192*.",
    ),
    'Não tenho nada guardado sobre você: nossas conversas não são armazenadas. Para eu passar a lembrar, mande *GUARDAR*.': (
        'No tengo nada guardado sobre ti: nuestras conversaciones no se almacenan. Para que empiece a recordar, envía *GUARDAR*.',
        "I have nothing saved about you: our conversations aren't stored. For me to start remembering, send *SAVE*.",
    ),
    'Guardar conversas': (
        'Guardar conversaciones',
        'Save conversations',
    ),
    'Lembretes de vacina': (
        'Recordatorios de vacunas',
        'Vaccine reminders',
    ),
    'Uso para melhorar o serviço': (
        'Uso para mejorar el servicio',
        'Use to improve the service',
    ),
    'Modo família': (
        'Modo familia',
        'Family mode',
    ),
    'Sua opinião é o que vai fazer o serviço melhorar: quando quiser, conte o que achou das respostas.': (
        'Tu opinión es lo que hará mejorar el servicio: cuando quieras, cuéntame qué te parecieron las respuestas.',
        'Your feedback is what will make the service better: whenever you like, tell me what you thought of the answers.',
    ),
    '📒 *Posso guardar nossas conversas?*\n\nCom isso, eu consigo te ajudar melhor:\n• lembro do que você já me contou, sem você precisar repetir;\n• levo em conta a idade do bebê, como ele mama e o que já aconteceu, e a resposta fica mais certeira para o seu caso.\n\nSe preferir não guardar, *tudo bem*: continuo respondendo suas dúvidas do mesmo jeito, só não lembro de uma conversa para a outra.\n\nO que fica guardado inclui informações de saúde, protegidas e usadas só para te atender. Se você passar 1 ano sem conversar comigo, sua conta fica inativa e é apagada 2 anos depois. Para apagar antes, mande *APAGAR*.\n\n{politica}*1* – Pode guardar\n*2* – Não guarde': (
        '📒 *¿Puedo guardar nuestras conversaciones?*\n\nAsí puedo ayudarte mejor:\n• recuerdo lo que ya me contaste, sin que tengas que repetirlo;\n• tengo en cuenta la edad del bebé, cómo se alimenta y lo que ya pasó, y la respuesta es más precisa para tu caso.\n\nSi prefieres no guardar, *está bien*: sigo respondiendo tus dudas igual, solo no recuerdo de una conversación a otra.\n\nLo que se guarda incluye información de salud, protegida y usada solo para atenderte. Si pasas 1 año sin conversar conmigo, tu cuenta queda inactiva y se borra 2 años después. Para borrarla antes, envía *BORRAR*.\n\n{politica}*1* – Puedes guardar\n*2* – No guardes',
        "📒 *May I save our conversations?*\n\nThat way I can help you better:\n• I remember what you've already told me, so you don't have to repeat it;\n• I take into account the baby's age, how they feed and what has happened, so the answer fits your situation better.\n\nIf you'd rather not save, *that's fine*: I'll keep answering your questions the same way, I just won't remember from one conversation to the next.\n\nWhat gets saved includes health information, protected and used only to help you. If you go 1 year without talking to me, your account becomes inactive and is deleted 2 years later. To delete it sooner, send *DELETE*.\n\n{politica}*1* – Yes, save\n*2* – Don't save",
    ),
    '📒 *O que eu tenho guardado sobre você:*': (
        '📒 *Lo que tengo guardado sobre ti:*',
        '📒 *What I have saved about you:*',
    ),
    '• Nenhuma conversa guardada': (
        '• Ninguna conversación guardada',
        '• No conversations saved',
    ),
    '*Suas autorizações:*': (
        '*Tus autorizaciones:*',
        '*Your permissions:*',
    ),
    'sim': (
        'sí',
        'yes',
    ),
    'não': (
        'no',
        'no',
    ),
    'Para apagar tudo, mande *APAGAR*. Para uma cópia completa, escreva para o e-mail da política de privacidade.': (
        'Para borrar todo, envía *BORRAR*. Para una copia completa, escribe al correo de la política de privacidad.',
        'To delete everything, send *DELETE*. For a full copy, write to the email in the privacy policy.',
    ),
    'Oi! Você pediu para entrar na fase de testes do LactAI e nosso número ficou fora do ar por um tempo. Desculpe a demora!': (
        '¡Hola! Pediste entrar a la fase de pruebas de LactAI y nuestro número estuvo fuera de servicio por un tiempo. ¡Disculpa la demora!',
        "Hi! You asked to join LactAI's testing phase and our number was down for a while. Sorry for the delay!",
    ),
    'Você chegou ao limite de {limite} perguntas de hoje nesta fase de testes. A contagem recomeça amanhã. 💛\n\nSe for uma situação urgente com o bebê, procure atendimento ou ligue *192*.': (
        'Llegaste al límite de {limite} preguntas de hoy en esta fase de pruebas. El conteo se reinicia mañana. 💛\n\nSi es una situación urgente con el bebé, busca atención o llama al *192*.',
        "You've reached today's limit of {limite} questions in this testing phase. The count restarts tomorrow. 💛\n\nIf it's urgent with the baby, seek care or call *192*.",
    ),
    'Qual é a sua dúvida? Se quiser ideias do que perguntar, mande *DICAS*.': (
        '¿Cuál es tu duda? Si quieres ideas de qué preguntar, envía *CONSEJOS*.',
        "What's your question? For ideas of what to ask, send *TIPS*.",
    ),
    '*Perfil:*': (
        '*Perfil:*',
        '*Profile:*',
    ),
    'Fonte:': (
        'Fuente:',
        'Source:',
    ),
    'Todos os detalhes: {url}': (
        'Todos los detalles: {url}',
        'All the details: {url}',
    ),
    '• Conversas guardadas desde {data}': (
        '• Conversaciones guardadas desde {data}',
        '• Conversations saved since {data}',
    ),
    '• {n} mensagens (suas e minhas)': (
        '• {n} mensajes (tuyos y míos)',
        '• {n} messages (yours and mine)',
    ),
    '• {bebes} bebê(s), {registros} anotações': (
        '• {bebes} bebé(s), {registros} anotaciones',
        '• {bebes} baby(ies), {registros} notes',
    ),
    'Nesta fase, cada pessoa pode fazer até *{n} perguntas por dia*.': (
        'En esta fase, cada persona puede hacer hasta *{n} preguntas por día*.',
        'In this phase, each person can ask up to *{n} questions per day*.',
    ),
    'Pode mandar suas dúvidas sobre amamentação e cuidados com o bebê, por texto ou por áudio.': (
        'Puedes enviar tus dudas sobre lactancia y cuidados del bebé, por texto o por audio.',
        'You can send your questions about breastfeeding and baby care, by text or voice message.',
    ),
    'Olá! Sou o assistente educativo de *amamentação e cuidados com o bebê*. Respondo de forma automatizada, com base em material técnico (Ministério da Saúde e literatura de aleitamento).\n\n*Importante:*\n• Não faço diagnóstico nem prescrevo tratamento.\n• Não substituo consulta com profissional de saúde.\n• Em emergência, ligue *192* (SAMU).\n\nSuas mensagens são usadas só para responder você. Envie *SAIR* a qualquer momento para encerrar e apagar seu histórico.': (
        '¡Hola! Soy el asistente educativo de *lactancia y cuidados del bebé*. Respondo de forma automatizada, con base en material técnico (Ministerio de Salud de Brasil y literatura sobre lactancia).\n\n*Importante:*\n• No hago diagnósticos ni receto tratamientos.\n• No reemplazo la consulta con un profesional de salud.\n• En una emergencia, llama al *192* (SAMU).\n\nTus mensajes se usan solo para responderte. Envía *SALIR* en cualquier momento para terminar y borrar tu historial.',
        "Hello! I'm the educational assistant for *breastfeeding and baby care*. I answer automatically, based on technical material (Brazilian Ministry of Health and breastfeeding literature).\n\n*Important:*\n• I don't diagnose or prescribe treatment.\n• I don't replace a visit with a health professional.\n• In an emergency, call *192* (SAMU ambulance).\n\nYour messages are used only to answer you. Send *STOP* at any time to end and erase your history.",
    ),
    'Pronto, seu número entrou na *fase de testes do LactAI*! 💛': (
        '¡Listo, tu número entró a la *fase de pruebas de LactAI*! 💛',
        "Done, your number has joined *LactAI's testing phase*! 💛",
    ),
    'Não consegui consultar o material agora. Tente de novo em alguns minutos.\n\nSe houver febre, dificuldade para respirar, sonolência fora do comum, recusa em mamar ou piora, procure atendimento médico.': (
        'No pude consultar el material ahora. Inténtalo de nuevo en unos minutos.\n\nSi hay fiebre, dificultad para respirar, somnolencia fuera de lo común, rechazo a mamar o empeoramiento, busca atención médica.',
        "I couldn't check the material right now. Please try again in a few minutes.\n\nIf there's fever, difficulty breathing, unusual drowsiness, refusal to feed or worsening, seek medical care.",
    ),
    'Não consegui gerar o link de pagamento agora. 🙈 Tente de novo em alguns minutos ou escreva para clara@watanabeaitech.com.': (
        'No pude generar el enlace de pago ahora. 🙈 Inténtalo de nuevo en unos minutos o escribe a clara@watanabeaitech.com.',
        "I couldn't create the payment link right now. 🙈 Please try again in a few minutes or write to clara@watanabeaitech.com.",
    ),
    'Não consegui cancelar agora. 🙈 Tente de novo em alguns minutos ou escreva para clara@watanabeaitech.com.': (
        'No pude cancelar ahora. 🙈 Inténtalo de nuevo en unos minutos o escribe a clara@watanabeaitech.com.',
        "I couldn't cancel right now. 🙈 Please try again in a few minutes or write to clara@watanabeaitech.com.",
    ),
    'Você não tem assinatura ativa para cancelar.': (
        'No tienes una suscripción activa para cancelar.',
        "You don't have an active subscription to cancel.",
    ),
    'Cancelei a renovação, mas não consegui fazer a devolução automática. 🙈 Não se preocupe: seu direito ao reembolso está garantido. Escreva para clara@watanabeaitech.com com o seu número de WhatsApp e devolvemos o valor.': (
        'Cancelé la renovación, pero no pude hacer la devolución automática. 🙈 No te preocupes: tu derecho al reembolso está garantizado. Escribe a clara@watanabeaitech.com con tu número de WhatsApp y te devolvemos el valor.',
        "I cancelled the renewal, but I couldn't make the automatic refund. 🙈 Don't worry: your right to a refund is guaranteed. Write to clara@watanabeaitech.com with your WhatsApp number and we'll return the amount.",
    ),
    'O Pix volta para a conta que pagou, normalmente em poucos minutos.': (
        'El Pix vuelve a la cuenta que pagó, normalmente en pocos minutos.',
        'The Pix goes back to the account that paid, usually within a few minutes.',
    ),
    'O estorno aparece na fatura do cartão em até 2 faturas, conforme o banco.': (
        'El reembolso aparece en el resumen de la tarjeta en hasta 2 facturas, según el banco.',
        'The refund shows up on your card statement within up to 2 billing cycles, depending on the bank.',
    ),
    'o valor pago': (
        'el valor pagado',
        'the amount paid',
    ),
    'hoje': (
        'hoy',
        'today',
    ),
    'Depois disso, você volta ao plano gratuito, sem perder nada do que está guardado. 💛': (
        'Después de eso, vuelves al plan gratuito, sin perder nada de lo que está guardado. 💛',
        "After that, you go back to the free plan, without losing anything that's saved. 💛",
    ),
    '💛 *LactAI Plus* — {preco}/mês\n• {limite} perguntas por mês\n• Modo família: até 3 pessoas dividem o plano e o histórico do bebê\n\nPara assinar, toque no link e escolha Pix, cartão ou boleto:\n{url}\n\nAssim que o pagamento for confirmado, eu te aviso aqui. Para cancelar quando quiser: *CANCELAR ASSINATURA*. Nos primeiros 7 dias, o mesmo comando devolve o dinheiro, na hora.\n\nRenovação, cancelamento e reembolso, em detalhes: {planos}': (
        '💛 *LactAI Plus* — {preco}/mes\n• {limite} preguntas por mes\n• Modo familia: hasta 3 personas comparten el plan y el historial del bebé\n\nPara suscribirte, toca el enlace y elige Pix, tarjeta o boleto:\n{url}\n\nEn cuanto se confirme el pago, te aviso aquí. Para cancelar cuando quieras: *CANCELAR SUSCRIPCIÓN*. En los primeros 7 días, el mismo comando te devuelve el dinero al instante.\n\nRenovación, cancelación y reembolso, en detalle: {planos}',
        "💛 *LactAI Plus* — {preco}/month\n• {limite} questions per month\n• Family mode: up to 3 people share the plan and the baby's history\n\nTo subscribe, tap the link and choose Pix, card or boleto:\n{url}\n\nAs soon as the payment is confirmed, I'll let you know here. To cancel at any time: *CANCEL SUBSCRIPTION*. In the first 7 days, the same command refunds your money right away.\n\nRenewal, cancellation and refunds, in detail: {planos}",
    ),
    'Você já é *LactAI Plus*, com o plano em dia até {data}. 💛 Para ver o uso do mês, *MEU PLANO*.': (
        'Ya eres *LactAI Plus*, con el plan al día hasta el {data}. 💛 Para ver el uso del mes, *MI PLAN*.',
        "You're already on *LactAI Plus*, paid up until {data}. 💛 To see this month's usage, *MY PLAN*.",
    ),
    'Pagamento confirmado! ✅ Seu *LactAI Plus* está ativo: {limite} perguntas por mês. Próxima renovação até {data}. Obrigada! 💛\n\nMudou de ideia? Nos próximos 7 dias, mande *CANCELAR ASSINATURA* e eu devolvo o dinheiro na hora.': (
        '¡Pago confirmado! ✅ Tu *LactAI Plus* está activo: {limite} preguntas por mes. Próxima renovación hasta el {data}. ¡Gracias! 💛\n\n¿Cambiaste de idea? En los próximos 7 días, envía *CANCELAR SUSCRIPCIÓN* y te devuelvo el dinero al instante.',
        "Payment confirmed! ✅ Your *LactAI Plus* is active: {limite} questions per month. Next renewal by {data}. Thank you! 💛\n\nChanged your mind? In the next 7 days, send *CANCEL SUBSCRIPTION* and I'll refund your money right away.",
    ),
    'há 1 dia': (
        'hace 1 día',
        '1 day ago',
    ),
    'Você pagou o LactAI Plus {quando}, então ainda pode desistir e receber o dinheiro de volta.\n\n*O que você prefere?*\n1 – Cancelar e receber {valor} de volta (o Plus termina agora)\n2 – Só cancelar a renovação{ate}': (
        'Pagaste LactAI Plus {quando}, así que todavía puedes desistir y recibir el dinero de vuelta.\n\n*¿Qué prefieres?*\n1 – Cancelar y recibir {valor} de vuelta (el Plus termina ahora)\n2 – Solo cancelar la renovación{ate}',
        'You paid for LactAI Plus {quando}, so you can still change your mind and get your money back.\n\n*What would you prefer?*\n1 – Cancel and get {valor} back (Plus ends now)\n2 – Only cancel the renewal{ate}',
    ),
    'O valor volta pelo mesmo meio do pagamento.': (
        'El valor vuelve por el mismo medio de pago.',
        'The amount goes back through the same payment method.',
    ),
    'Pronto: cancelei a assinatura e devolvi {valor}. ✅ {prazo}\n\nVocê volta ao plano gratuito agora, sem perder nada do que está guardado. 💛': (
        'Listo: cancelé la suscripción y devolví {valor}. ✅ {prazo}\n\nVuelves al plan gratuito ahora, sin perder nada de lo que está guardado. 💛',
        "Done: I cancelled the subscription and refunded {valor}. ✅ {prazo}\n\nYou're back on the free plan now, without losing anything that's saved. 💛",
    ),
    'Pronto, cancelei a renovação da sua assinatura.': (
        'Listo, cancelé la renovación de tu suscripción.',
        "Done, I cancelled your subscription's renewal.",
    ),
    'há {n} dias': (
        'hace {n} días',
        '{n} days ago',
    ),
    '(o Plus continua até {data})': (
        '(el Plus sigue hasta el {data})',
        '(Plus continues until {data})',
    ),
    'O que já foi pago vale até {data}.': (
        'Lo que ya pagaste vale hasta el {data}.',
        'What you already paid is valid until {data}.',
    ),
    '\n\n📷 Dica: mande uma *foto da página de vacinas da caderneta* que eu anoto as que o bebê já tomou.': (
        '\n\n📷 Consejo: envía una *foto de la página de vacunas de la libreta* y anoto las que el bebé ya recibió.',
        "\n\n📷 Tip: send a *photo of the booklet's vaccine page* and I'll record the ones the baby has already had.",
    ),
    '\n\n📷 Quer que eu anote as vacinas que o bebê já tomou? Mande *PERFIL* (para eu saber a data de nascimento) e depois uma foto da página de vacinas da caderneta.': (
        '\n\n📷 ¿Quieres que anote las vacunas que el bebé ya recibió? Envía *PERFIL* (para saber la fecha de nacimiento) y después una foto de la página de vacunas de la libreta.',
        "\n\n📷 Want me to record the vaccines the baby has already had? Send *PROFILE* (so I know the date of birth) and then a photo of the booklet's vaccine page.",
    ),
    'Atualizado! ✅ Para ver tudo, *MEUS DADOS*.': (
        '¡Actualizado! ✅ Para ver todo, *MIS DATOS*.',
        'Updated! ✅ To see everything, *MY DATA*.',
    ),
    'Quer que eu atualize o seu perfil?\n• {descricao}\n\n1 – Sim\n2 – Não': (
        '¿Quieres que actualice tu perfil?\n• {descricao}\n\n1 – Sí\n2 – No',
        'Do you want me to update your profile?\n• {descricao}\n\n1 – Yes\n2 – No',
    ),
    'Combinado, não alterei nada.': (
        'De acuerdo, no cambié nada.',
        "OK, I didn't change anything.",
    ),
    'Para assinar, escreva para clara@watanabeaitech.com.': (
        'Para suscribirte, escribe a clara@watanabeaitech.com.',
        'To subscribe, write to clara@watanabeaitech.com.',
    ),
    'Você usou as {n} perguntas do LactAI Plus deste mês. 💛 Elas voltam em {data}.': (
        'Usaste las {n} preguntas de LactAI Plus de este mes. 💛 Vuelven el {data}.',
        "You've used the {n} LactAI Plus questions for this month. 💛 They come back on {data}.",
    ),
    'Você usou as {n} perguntas do plano gratuito deste mês. 💛 Elas voltam em {data}.': (
        'Usaste las {n} preguntas del plan gratuito de este mes. 💛 Vuelven el {data}.',
        "You've used the {n} free-plan questions for this month. 💛 They come back on {data}.",
    ),
    'Em caso de emergência com o bebê, ligue *192*.': (
        'En caso de emergencia con el bebé, llama al *192*.',
        'In an emergency with the baby, call *192*.',
    ),
    'gratuito': (
        'gratuito',
        'free',
    ),
    '*Quanto custa:* o plano gratuito tem *{gratis} perguntas por mês*, sem cartão e sem cobrança automática. Quem quiser mais pode assinar o *LactAI Plus* ({preco}/mês, {plus} perguntas). Preços, pagamento, cancelamento e reembolso: {planos}': (
        '*Cuánto cuesta:* el plan gratuito tiene *{gratis} preguntas por mes*, sin tarjeta y sin cobros automáticos. Quien quiera más puede suscribirse a *LactAI Plus* ({preco}/mes, {plus} preguntas). Precios, pago, cancelación y reembolso: {planos}',
        '*How much it costs:* the free plan has *{gratis} questions per month*, no card and no automatic charges. If you want more, you can subscribe to *LactAI Plus* ({preco}/month, {plus} questions). Prices, payment, cancellation and refunds: {planos}',
    ),
    'Você chegou ao limite de {n} perguntas de hoje. A contagem recomeça amanhã. 💛\n\nSe for uma situação urgente com o bebê, procure atendimento ou ligue *192*.': (
        'Llegaste al límite de {n} preguntas de hoy. El conteo se reinicia mañana. 💛\n\nSi es una situación urgente con el bebé, busca atención o llama al *192*.',
        "You've reached today's limit of {n} questions. The count restarts tomorrow. 💛\n\nIf it's urgent with the baby, seek care or call *192*.",
    ),
    'Resta 1 pergunta do plano gratuito este mês.': (
        'Queda 1 pregunta del plan gratuito este mes.',
        '1 free-plan question left this month.',
    ),
    '📋 *Seu plano: {plano}*\n• {usadas} de {total} perguntas usadas neste ciclo\n• Renova em {data}\n\nEmergências, cumprimentos e comandos não contam.': (
        '📋 *Tu plan: {plano}*\n• {usadas} de {total} preguntas usadas en este ciclo\n• Se renueva el {data}\n\nEmergencias, saludos y comandos no cuentan.',
        "📋 *Your plan: {plano}*\n• {usadas} of {total} questions used this cycle\n• Renews on {data}\n\nEmergencies, greetings and commands don't count.",
    ),
    'Para assinar o LactAI Plus: *ASSINAR*.': (
        'Para suscribirte a LactAI Plus: *SUSCRIBIR*.',
        'To subscribe to LactAI Plus: *SUBSCRIBE*.',
    ),
    'Para assinar, mande *ASSINAR*. Como funciona o pagamento, o cancelamento e o reembolso: {planos}': (
        'Para suscribirte, envía *SUSCRIBIR*. Cómo funciona el pago, la cancelación y el reembolso: {planos}',
        'To subscribe, send *SUBSCRIBE*. How payment, cancellation and refunds work: {planos}',
    ),
    'Para assinar: {link}': (
        'Para suscribirte: {link}',
        'To subscribe: {link}',
    ),
    'Esta foi a última pergunta do plano gratuito deste mês. Elas voltam em {data}.': (
        'Esta fue la última pregunta del plan gratuito de este mes. Vuelven el {data}.',
        'That was the last free-plan question this month. They come back on {data}.',
    ),
    'Para cancelar a renovação: *CANCELAR ASSINATURA*.': (
        'Para cancelar la renovación: *CANCELAR SUSCRIPCIÓN*.',
        'To cancel the renewal: *CANCEL SUBSCRIPTION*.',
    ),
    'Com o *LactAI Plus* ({preco}/mês), são {plus} perguntas por mês.': (
        'Con *LactAI Plus* ({preco}/mes), son {plus} preguntas por mes.',
        'With *LactAI Plus* ({preco}/month), you get {plus} questions per month.',
    ),
    'Restam {n} perguntas do plano gratuito este mês.': (
        'Quedan {n} preguntas del plan gratuito este mes.',
        '{n} free-plan questions left this month.',
    ),
    'Obrigada! 💛 Como você não é mãe, pai ou responsável legal, eu não guardo informações sobre o bebê — é uma regra de proteção de dados de crianças. Continuo respondendo todas as suas dúvidas normalmente.': (
        '¡Gracias! 💛 Como no eres la madre, el padre ni responsable legal, no guardo información sobre el bebé: es una regla de protección de datos de niños. Sigo respondiendo todas tus dudas normalmente.',
        "Thank you! 💛 Since you're not the mother, father or legal guardian, I don't save information about the baby: it's a children's data protection rule. I'll keep answering all your questions as usual.",
    ),
    'Tudo bem! Sem saber se você é mãe, pai ou responsável legal, eu não guardo informações sobre o bebê — é uma regra de proteção de dados de crianças. Se quiser responder depois, mande *PERFIL*. Qual é a sua dúvida?': (
        '¡Está bien! Sin saber si eres la madre, el padre o responsable legal, no guardo información sobre el bebé: es una regla de protección de datos de niños. Si quieres responder después, envía *PERFIL*. ¿Cuál es tu duda?',
        "That's fine! Without knowing whether you're the mother, father or legal guardian, I don't save information about the baby: it's a children's data protection rule. If you want to answer later, send *PROFILE*. What's your question?",
    ),
    'só peito': (
        'solo pecho',
        'breast only',
    ),
    'peito e fórmula': (
        'pecho y fórmula',
        'breast and formula',
    ),
    'só fórmula': (
        'solo fórmula',
        'formula only',
    ),
    'leite e outros alimentos': (
        'leche y otros alimentos',
        'milk and other foods',
    ),
    'Para eu te conhecer melhor, umas perguntas rápidas — leva menos de um minuto. Pode responder *PULAR* em qualquer uma, ou *PARAR* para continuar outra hora.\n\n*Você é:*\n1 – Mãe\n2 – Pai\n3 – Responsável legal\n4 – Outra pessoa\n\n_Se você não for mãe, pai ou responsável legal, continuo te atendendo normalmente, mas não guardo informações sobre o bebê: a lei de proteção de dados (LGPD) só permite isso com a autorização deles._': (
        'Para conocerte mejor, unas preguntas rápidas: toma menos de un minuto. Puedes responder *SALTAR* en cualquiera, o *PARAR* para seguir en otro momento.\n\n*Tú eres:*\n1 – Madre\n2 – Padre\n3 – Responsable legal\n4 – Otra persona\n\n_Si no eres la madre, el padre ni responsable legal, te sigo atendiendo normalmente, pero no guardo información sobre el bebé: la ley de protección de datos de Brasil (LGPD) solo lo permite con su autorización._',
        "To get to know you better, a few quick questions: it takes less than a minute. You can answer *SKIP* to any of them, or *STOP* to continue another time.\n\n*You are:*\n1 – Mother\n2 – Father\n3 – Legal guardian\n4 – Someone else\n\n_If you're not the mother, father or legal guardian, I'll keep helping you as usual, but I won't save information about the baby: Brazil's data protection law (LGPD) only allows that with their permission._",
    ),
    '*O bebê já nasceu?*\n1 – Ainda não, a gestação está em andamento\n2 – Já nasceu': (
        '*¿El bebé ya nació?*\n1 – Todavía no, el embarazo está en curso\n2 – Ya nació',
        "*Has the baby been born?*\n1 – Not yet, I'm pregnant\n2 – Yes, the baby was born",
    ),
    '*Qual a data prevista para o parto?* (ex.: 15/03/2027)': (
        '*¿Cuál es la fecha prevista del parto?* (ej.: 15/03/2027)',
        "*What's the due date?* (day/month/year, e.g.: 15/03/2027)",
    ),
    '*Qual a data de nascimento do bebê?* (ex.: 03/10/2026)': (
        '*¿Cuál es la fecha de nacimiento del bebé?* (ej.: 03/10/2026)',
        "*What's the baby's date of birth?* (day/month/year, e.g.: 03/10/2026)",
    ),
    '*É menina ou menino?*\n1 – Menina\n2 – Menino': (
        '*¿Es niña o niño?*\n1 – Niña\n2 – Niño',
        '*Is it a girl or a boy?*\n1 – Girl\n2 – Boy',
    ),
    '*Qual foi o último peso do bebê?* (ex.: 4,2 kg)': (
        '*¿Cuál fue el último peso del bebé?* (ej.: 4,2 kg)',
        "*What was the baby's last weight?* (e.g.: 4.2 kg)",
    ),
    '*E o último comprimento (altura)?* (ex.: 55 cm)': (
        '*¿Y la última talla (longitud)?* (ej.: 55 cm)',
        '*And the last length (height)?* (e.g.: 55 cm)',
    ),
    '*Como o bebê está se alimentando agora?*\n1 – Só peito\n2 – Peito e fórmula\n3 – Só fórmula\n4 – Leite e outros alimentos': (
        '*¿Cómo se está alimentando el bebé ahora?*\n1 – Solo pecho\n2 – Pecho y fórmula\n3 – Solo fórmula\n4 – Leche y otros alimentos',
        '*How is the baby feeding now?*\n1 – Breast only\n2 – Breast and formula\n3 – Formula only\n4 – Milk and other foods',
    ),
    '*Por último: quantos anos você tem?*': (
        '*Por último: ¿cuántos años tienes?*',
        '*Last one: how old are you?*',
    ),
    '*Por último: quantos anos tem a mãe do bebê?*': (
        '*Por último: ¿cuántos años tiene la madre del bebé?*',
        "*Last one: how old is the baby's mother?*",
    ),
    'mãe': (
        'madre',
        'mother',
    ),
    'pai': (
        'padre',
        'father',
    ),
    'responsável legal': (
        'responsable legal',
        'legal guardian',
    ),
    'outro cuidador(a)': (
        'otro cuidador(a)',
        'other caregiver',
    ),
    'Para eu te conhecer: *você é:*\n1 – Mãe\n2 – Pai\n3 – Responsável legal\n4 – Outra pessoa': (
        'Para conocerte: *tú eres:*\n1 – Madre\n2 – Padre\n3 – Responsable legal\n4 – Otra persona',
        'To get to know you: *you are:*\n1 – Mother\n2 – Father\n3 – Legal guardian\n4 – Someone else',
    ),
    'Tudo bem, paramos por aqui. Quando quiser continuar, mande *PERFIL*. Qual é a sua dúvida?': (
        'Está bien, paramos aquí. Cuando quieras seguir, envía *PERFIL*. ¿Cuál es tu duda?',
        "All right, we'll stop here. When you want to continue, send *PROFILE*. What's your question?",
    ),
    'Anotado! 💛 Agora, qual é a sua dúvida?': (
        '¡Anotado! 💛 Ahora, ¿cuál es tu duda?',
        "Got it! 💛 Now, what's your question?",
    ),
    'nada por enquanto': (
        'nada por ahora',
        'nothing yet',
    ),
    '1 dia': (
        '1 día',
        '1 day',
    ),
    '1 mês': (
        '1 mes',
        '1 month',
    ),
    '{anos} anos e {meses} meses': (
        '{anos} años y {meses} meses',
        '{anos} years and {meses} months',
    ),
    'Comprimento do bebê: {cm} cm em {data}': (
        'Talla del bebé: {cm} cm el {data}',
        "Baby's length: {cm} cm on {data}",
    ),
    'Pronto, anotei! 📒 {anotado}.\n\nVou levar isso em conta nas respostas. Quando o bebê for pesado ou medido de novo, é só me contar — ou mandar *PERFIL* para responder tudo de novo. Para ver o que guardei, *MEUS DADOS*.': (
        '¡Listo, anoté! 📒 {anotado}.\n\nLo voy a tener en cuenta en las respuestas. Cuando pesen o midan al bebé de nuevo, solo cuéntame, o envía *PERFIL* para responder todo otra vez. Para ver lo que guardé, *MIS DATOS*.',
        "Done, I've noted it! 📒 {anotado}.\n\nI'll take this into account in my answers. When the baby is weighed or measured again, just tell me, or send *PROFILE* to answer everything again. To see what I saved, *MY DATA*.",
    ),
    'Sua idade: {n} anos': (
        'Tu edad: {n} años',
        'Your age: {n} years',
    ),
    'Peso do bebê: {peso} kg em {data}': (
        'Peso del bebé: {peso} kg el {data}',
        "Baby's weight: {peso} kg on {data}",
    ),
    'Não entendi 🙈': (
        'No entendí 🙈',
        "I didn't understand 🙈",
    ),
    'você': (
        'tú',
        'you',
    ),
    '{n} dias': (
        '{n} días',
        '{n} days',
    ),
    '{n} meses': (
        '{n} meses',
        '{n} months',
    ),
    'Quem conversa: {quem}': (
        'Quién conversa: {quem}',
        "Who's chatting: {quem}",
    ),
    'Idade da mãe: cerca de {n} anos': (
        'Edad de la madre: unos {n} años',
        "Mother's age: about {n} years",
    ),
    'Gestante, parto previsto para {data}': (
        'Embarazada, parto previsto para el {data}',
        'Pregnant, due on {data}',
    ),
    'nascido em {data} ({idade})': (
        'nacido el {data} ({idade})',
        'born on {data} ({idade})',
    ),
    'menina': (
        'niña',
        'girl',
    ),
    'menino': (
        'niño',
        'boy',
    ),
    'Bebê: {dados}': (
        'Bebé: {dados}',
        'Baby: {dados}',
    ),
    'nasceu em {data}': (
        'nació el {data}',
        'born on {data}',
    ),
    'último peso {peso} kg em {data}': (
        'último peso {peso} kg el {data}',
        'last weight {peso} kg on {data}',
    ),
    'comprimento {cm} cm em {data}': (
        'talla {cm} cm el {data}',
        'length {cm} cm on {data}',
    ),
    'alimentação: {tipo}': (
        'alimentación: {tipo}',
        'feeding: {tipo}',
    ),
    'Vacinas anotadas (lidas da caderneta, conferidas pela pessoa): {lista}': (
        'Vacunas anotadas (leídas de la libreta, confirmadas por la persona): {lista}',
        'Recorded vaccines (read from the booklet, confirmed by the person): {lista}',
    ),
    'parto previsto para {data}': (
        'parto previsto para el {data}',
        'due on {data}',
    ),
    '{quem}: {idade} anos': (
        '{quem}: {idade} años',
        '{quem}: {idade} years',
    ),
    'Como me preparar para amamentar ainda na gravidez?': (
        '¿Cómo me preparo para amamantar durante el embarazo?',
        "How can I prepare to breastfeed while I'm pregnant?",
    ),
    'Como é a primeira mamada depois do parto?': (
        '¿Cómo es la primera toma después del parto?',
        'What is the first feed after birth like?',
    ),
    'Como o pai (ou parceria) pode ajudar na amamentação?': (
        '¿Cómo puede ayudar el padre (o la pareja) en la lactancia?',
        'How can the father (or partner) help with breastfeeding?',
    ),
    'Quais vacinas são indicadas na gestação?': (
        '¿Qué vacunas se recomiendan en el embarazo?',
        'Which vaccines are recommended during pregnancy?',
    ),
    'Quantas vezes por dia o bebê deve mamar?': (
        '¿Cuántas veces al día debe mamar el bebé?',
        'How many times a day should the baby feed?',
    ),
    'Como saber se a pega está certa? Está doendo para amamentar.': (
        '¿Cómo sé si el agarre está bien? Me duele amamantar.',
        'How do I know if the latch is right? Breastfeeding hurts.',
    ),
    'O bebê acorda muito à noite. Isso é normal?': (
        'El bebé se despierta mucho de noche. ¿Es normal?',
        'The baby wakes up a lot at night. Is that normal?',
    ),
    'Posso tomar remédio para dor de cabeça amamentando?': (
        '¿Puedo tomar un medicamento para el dolor de cabeza mientras amamanto?',
        'Can I take a headache medicine while breastfeeding?',
    ),
    'Como faço para doar leite materno?': (
        '¿Cómo puedo donar leche materna?',
        'How can I donate breast milk?',
    ),
    'Até quando é recomendado amamentar?': (
        '¿Hasta cuándo se recomienda amamantar?',
        'Until what age is breastfeeding recommended?',
    ),
    'Como fica a amamentação junto com a comida?': (
        '¿Cómo sigue la lactancia junto con la comida?',
        'How does breastfeeding continue alongside solid food?',
    ),
    'Quais vacinas o bebê toma nesta idade?': (
        '¿Qué vacunas recibe el bebé a esta edad?',
        'Which vaccines does the baby get at this age?',
    ),
    'O bebê ainda acorda à noite para mamar. Isso é normal?': (
        'El bebé todavía se despierta de noche para mamar. ¿Es normal?',
        'The baby still wakes at night to feed. Is that normal?',
    ),
    'Posso tomar remédio amamentando?': (
        '¿Puedo tomar medicamentos mientras amamanto?',
        'Can I take medicine while breastfeeding?',
    ),
    '💡 *Ideias do que me perguntar:*': (
        '💡 *Ideas de qué preguntarme:*',
        '💡 *Ideas of what to ask me:*',
    ),
    '*E também:*': (
        '*Y también:*',
        '*And also:*',
    ),
    '• 📸 Mande uma *foto da página de vacinas da caderneta*: eu anoto as vacinas que o bebê já tomou.': (
        '• 📸 Envía una *foto de la página de vacunas de la libreta*: anoto las vacunas que el bebé ya recibió.',
        "• 📸 Send a *photo of the booklet's vaccine page*: I'll record the vaccines the baby has already had.",
    ),
    '• 💉 Pergunte das *vacinas*: eu separo o que tem no SUS e o que é da rede particular, com a idade de cada uma.': (
        '• 💉 Pregunta sobre *vacunas*: separo lo que ofrece el SUS (sistema público de Brasil) y lo que es de la red privada, con la edad de cada una.',
        "• 💉 Ask about *vaccines*: I separate what the SUS (Brazil's public system) offers from what's in private clinics, with the age for each one.",
    ),
    '• 📋 *MEUS DADOS* mostra o que eu guardei; *PERFIL* atualiza.': (
        '• 📋 *MIS DATOS* muestra lo que guardé; *PERFIL* lo actualiza.',
        '• 📋 *MY DATA* shows what I saved; *PROFILE* updates it.',
    ),
    '_Para ver estas ideias de novo, mande *DICAS*._': (
        '_Para ver estas ideas de nuevo, envía *CONSEJOS*._',
        '_To see these ideas again, send *TIPS*._',
    ),
    'Pode perguntar do seu jeito, por texto ou áudio.': (
        'Pregunta a tu manera, por texto o audio.',
        'Ask in your own words, by text or voice message.',
    ),
    'Pode perguntar do seu jeito, por texto.': (
        'Pregunta a tu manera, por texto.',
        'Ask in your own words, by text.',
    ),
    '💡 *Ideias do que me perguntar para essa fase do bebê:*': (
        '💡 *Ideas de qué preguntarme para esta etapa del bebé:*',
        '💡 *Ideas of what to ask me for this stage of the baby:*',
    ),
    '💡 *Ideias do que me perguntar para a gestação:*': (
        '💡 *Ideas de qué preguntarme para el embarazo:*',
        '💡 *Ideas of what to ask me for pregnancy:*',
    ),
    '1 ano': (
        '1 año',
        '1 year',
    ),
    '{n} anos': (
        '{n} años',
        '{n} years',
    ),
    '{anos} e {meses}': (
        '{anos} y {meses}',
        '{anos} and {meses}',
    ),
    'sua bebê': (
        'tu bebé',
        'your baby',
    ),
    'seu bebê': (
        'tu bebé',
        'your baby',
    ),
}
