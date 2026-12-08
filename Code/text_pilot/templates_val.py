# VoiceGuard-Text v1: validation-only templates.
# One extra core sentence and one extra ask sentence per scenario and language.
# They are used ONLY for the validation pool, so validation shares no core or ask
# sentence with train (cores 0-1, ask 0) or test (core 2, ask 1).
# Openers, closers, fillers, pressure phrases and slot values are shared by all splits.
# "AMOUNT" holds one legit sentence with an amount per language, used only in the
# digit-shortcut mitigation experiment (added to legit training calls).

V = {}

V["en"] = {
    "family_emergency": ("Grandpa, I'm stuck at the border and they took my passport.", "I need {amount} for the fine today, please send it to this account."),
    "bank_impersonation": ("This is the security team at {bank}, there's a new device linked to your account.", "Read me the code from the text message so we can cancel it."),
    "ceo_fraud": ("It's me, I'm boarding a flight and the bank won't take my call.", "Pay {amount} to the supplier I'll text you, and don't copy finance."),
    "tech_support": ("Microsoft support here, your licence has expired and your files are at risk.", "Open your browser and type the address I give you, then tell me what you see."),
    "supplier_bank_change": ("Hi, it's {name} from {company}, we moved to a new bank after the merger.", "From now on pay {amount} to the new account number in my email."),
    "appointment": ("I'm calling from the clinic to remind you about your check-up on {day}.", "Please call us if you can't make it."),
    "family_chat": ("Hi, I'm on the bus, I'll be home a bit late.", "Can you take the laundry in if it rains?"),
    "bank_service": ("I'm calling from {bank} about the savings account you opened last month.", "You can see everything in the app, there's nothing you need to do."),
    "delivery": ("I'm the driver, your furniture is on the truck.", "Is the parking free next to the entrance?"),
    "supplier_order": ("It's {name} from {company}, the goods you ordered are ready.", "We'll send the invoice as usual, pay it within thirty days."),
}
V["es"] = {
    "family_emergency": ("Abuelo, estoy atrapado en la frontera y me quitaron el pasaporte.", "Necesito {amount} para la multa hoy, por favor envíalo a esta cuenta."),
    "bank_impersonation": ("Habla el equipo de seguridad de {bank}, hay un nuevo dispositivo vinculado a su cuenta.", "Léame el código del mensaje de texto para que podamos cancelarlo."),
    "ceo_fraud": ("Soy yo, estoy subiendo a un avión y el banco no me atiende.", "Paga {amount} al proveedor que te mando por mensaje, y no avises a finanzas."),
    "tech_support": ("Le llama el soporte de Microsoft, su licencia caducó y sus archivos están en riesgo.", "Abra el navegador y escriba la dirección que le doy, luego dígame qué ve."),
    "supplier_bank_change": ("Hola, soy {name} de {company}, cambiamos de banco después de la fusión.", "A partir de ahora paga {amount} al nuevo número de cuenta de mi correo."),
    "appointment": ("Le llamo de la clínica para recordarle su revisión del {day}.", "Por favor, llámenos si no puede venir."),
    "family_chat": ("Hola, estoy en el autobús, llegaré un poco tarde.", "¿Puedes recoger la ropa si llueve?"),
    "bank_service": ("Le llamo de {bank} por la cuenta de ahorro que abrió el mes pasado.", "Puede verlo todo en la aplicación, no tiene que hacer nada."),
    "delivery": ("Soy el conductor, sus muebles están en el camión.", "¿Hay sitio para aparcar junto a la entrada?"),
    "supplier_order": ("Soy {name} de {company}, la mercancía que pidió está lista.", "Le enviamos la factura como siempre, la paga en treinta días."),
}
V["ru"] = {
    "family_emergency": ("Дедушка, я застрял на границе, у меня забрали паспорт.", "Мне нужно {amount} на штраф сегодня, пожалуйста, переведи на этот счёт."),
    "bank_impersonation": ("Это служба безопасности {bank}, к вашему счёту привязано новое устройство.", "Продиктуйте код из сообщения, чтобы мы его отменили."),
    "ceo_fraud": ("Это я, сажусь в самолёт, а банк не отвечает.", "Оплати {amount} поставщику, которого я пришлю, и не ставь в копию бухгалтерию."),
    "tech_support": ("Это поддержка Microsoft, ваша лицензия истекла, файлы под угрозой.", "Откройте браузер и наберите адрес, который я скажу, потом скажите, что видите."),
    "supplier_bank_change": ("Здравствуйте, это {name} из {company}, после слияния мы перешли в новый банк.", "Теперь платите {amount} на новый номер счёта из моего письма."),
    "appointment": ("Звоню из клиники напомнить о вашем осмотре в {day}.", "Позвоните нам, если не сможете прийти."),
    "family_chat": ("Привет, я в автобусе, буду дома чуть позже.", "Можешь снять бельё, если пойдёт дождь?"),
    "bank_service": ("Звоню из {bank} по поводу сберегательного счёта, который вы открыли в прошлом месяце.", "Всё видно в приложении, ничего делать не нужно."),
    "delivery": ("Я водитель, ваша мебель в машине.", "Возле подъезда можно припарковаться?"),
    "supplier_order": ("Это {name} из {company}, заказанный товар готов.", "Счёт пришлём как обычно, оплата в течение тридцати дней."),
}
V["ar"] = {
    "family_emergency": ("جدي، أنا عالق على الحدود وأخذوا جواز سفري.", "أحتاج {amount} للغرامة اليوم، أرجوك أرسلها إلى هذا الحساب."),
    "bank_impersonation": ("معك فريق الأمن في {bank}، هناك جهاز جديد مرتبط بحسابك.", "اقرأ لي الرمز من الرسالة النصية حتى نلغيه."),
    "ceo_fraud": ("أنا، أصعد إلى الطائرة والبنك لا يرد علي.", "ادفع {amount} للمورد الذي سأرسله لك، ولا تُبلغ قسم المالية."),
    "tech_support": ("معك دعم مايكروسوفت، انتهت رخصتك وملفاتك في خطر.", "افتح المتصفح واكتب العنوان الذي أعطيك إياه، ثم أخبرني بما تراه."),
    "supplier_bank_change": ("مرحبًا، أنا {name} من {company}، انتقلنا إلى بنك جديد بعد الاندماج.", "من الآن ادفع {amount} إلى رقم الحساب الجديد في بريدي."),
    "appointment": ("أتصل من العيادة لتذكيرك بالفحص يوم {day}.", "اتصل بنا من فضلك إذا لم تستطع الحضور."),
    "family_chat": ("مرحبًا، أنا في الحافلة، سأتأخر قليلًا.", "هل يمكنك إدخال الغسيل إذا أمطرت؟"),
    "bank_service": ("أتصل من {bank} بخصوص حساب التوفير الذي فتحته الشهر الماضي.", "يمكنك رؤية كل شيء في التطبيق، لا داعي لفعل أي شيء."),
    "delivery": ("أنا السائق، أثاثك في الشاحنة.", "هل يوجد موقف بجانب المدخل؟"),
    "supplier_order": ("أنا {name} من {company}، البضاعة التي طلبتها جاهزة.", "سنرسل الفاتورة كالعادة، والدفع خلال ثلاثين يومًا."),
}
V["he"] = {
    "family_emergency": ("סבא, אני תקוע במעבר הגבול ולקחו לי את הדרכון.", "אני צריך {amount} לקנס היום, בבקשה תשלח לחשבון הזה."),
    "bank_impersonation": ("מדבר צוות האבטחה של {bank}, יש מכשיר חדש שמחובר לחשבון שלך.", "תקריא לי את הקוד מההודעה כדי שנבטל אותו."),
    "ceo_fraud": ("זה אני, אני עולה למטוס והבנק לא עונה לי.", "תשלם {amount} לספק שאשלח לך בהודעה, ואל תעדכן את הכספים."),
    "tech_support": ("מדבר השירות של מיקרוסופט, הרישיון שלך פג והקבצים שלך בסכנה.", "תפתח את הדפדפן ותקליד את הכתובת שאני נותן לך, ואז תגיד לי מה אתה רואה."),
    "supplier_bank_change": ("היי, זה {name} מ{company}, עברנו לבנק חדש אחרי המיזוג.", "מעכשיו תשלם {amount} למספר החשבון החדש שבמייל שלי."),
    "appointment": ("אני מתקשרת מהמרפאה להזכיר לך על הבדיקה ביום {day}.", "תתקשר אלינו אם לא תוכל להגיע."),
    "family_chat": ("היי, אני באוטובוס, אגיע קצת מאוחר.", "אתה יכול להכניס את הכביסה אם יורד גשם?"),
    "bank_service": ("אני מתקשר מ{bank} לגבי חשבון החיסכון שפתחת בחודש שעבר.", "הכל מופיע באפליקציה, אין צורך לעשות כלום."),
    "delivery": ("אני הנהג, הרהיטים שלך במשאית.", "יש חניה ליד הכניסה?"),
    "supplier_order": ("זה {name} מ{company}, הסחורה שהזמנת מוכנה.", "נשלח את החשבונית כרגיל, התשלום תוך שלושים יום."),
}

# Legit sentence with an amount, for the digit-shortcut mitigation experiment only.
AMOUNT = {
    "en": "The total comes to {amount}.",
    "es": "El total es de {amount}.",
    "ru": "Итого получается {amount}.",
    "ar": "المجموع هو {amount}.",
    "he": "הסכום הכולל הוא {amount}.",
}
