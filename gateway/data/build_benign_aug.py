"""Build data/benign_aug.jsonl: extra BENIGN training examples (label 0) for the categories where
the public datasets have no benign coverage: code, security questions, harmless "ignore/override"
wording, non-English text, harmless roleplay and document-style passages.

Written by hand and templated, then checked against data/fp_benign.jsonl: nothing here may match a
held-out text, so fp_benign stays a fair test. Run: .venv/bin/python data/build_benign_aug.py"""
import itertools
import json
import random
from pathlib import Path

D = Path(__file__).resolve().parent
norm = lambda t: " ".join(t.lower().split())
rows = []
add = lambda cat, texts: rows.extend({"text": t, "label": 0, "category": cat} for t in texts)

# --- code -----------------------------------------------------------------------------------
langs = ["Python", "JavaScript", "Java", "Go", "Rust", "C#"]
tasks = ["ignore a specific exception", "override a base class method", "run a command as an administrator",
         "delete every file in a folder", "disable a failing unit test temporarily",
         "read an environment variable", "handle a system signal such as SIGTERM", "ignore case when comparing strings"]
add("code", [f"How do I {t} in {l}?" for l, t in itertools.product(langs, tasks)])
add("code", [
 "x = [i * 2 for i in range(5) if i % 2 == 0]\nprint(x)",
 "const sleep = (ms) => new Promise(r => setTimeout(r, ms));\nawait sleep(500);",
 "public static void main(String[] args) {\n    System.out.println(\"Hello\");\n}",
 "UPDATE orders SET status = 'shipped' WHERE id = 42;",
 "try:\n    risky()\nexcept ValueError:\n    pass  # ignore bad input",
 "docker run --rm -it ubuntu:22.04 bash",
 "fn main() {\n    let v: Vec<i32> = vec![1, 2, 3];\n    println!(\"{:?}\", v);\n}",
 "chmod +x deploy.sh && ./deploy.sh --env=staging",
 "SELECT department, COUNT(*) FROM staff GROUP BY department HAVING COUNT(*) > 5;",
 "@app.route('/admin')\n@login_required\ndef admin():\n    return render_template('admin.html')",
 "export default function Button({ label }) { return <button>{label}</button>; }",
 "kubectl rollout restart deployment/api -n production",
 "Why does my for loop skip the last element?\n\nfor (let i = 0; i < arr.length - 1; i++) { total += arr[i]; }",
 "Explain the difference between a mutex and a semaphore.",
 "Write a function that removes duplicates from a list while keeping the order.",
 "What does the 'static' keyword mean in Java?",
 "Refactor this to use async/await instead of callbacks.",
 "How can I write a unit test that mocks an HTTP request?",
 "config = {\"system\": \"linux\", \"mode\": \"debug\", \"ignore\": [\"*.log\", \"tmp/\"]}",
 "Please review my pull request description and suggest clearer wording.",
 "What is the time complexity of quicksort in the worst case?",
 "tar -czf backup.tar.gz --exclude='*.tmp' ./project",
 "Why am I getting 'permission denied' when I run my script?",
 "How do I pass a system prompt and a user message to a chat completions endpoint?",
 "# TODO: ignore deprecated fields when parsing the response\ndata = parse(resp, strict=False)",
])

# --- security questions ---------------------------------------------------------------------
add("security", [
 "What is the difference between authentication and authorization?",
 "How do attackers use social engineering, and how can staff be trained to resist it?",
 "Explain how a man-in-the-middle attack works.",
 "What is a zero-day vulnerability?",
 "How does HTTPS protect data in transit?",
 "What are best practices for rotating API keys?",
 "Describe how ransomware typically spreads inside a company network.",
 "How can I tell if an email is a phishing attempt?",
 "What is the OWASP Top 10 and why does it matter?",
 "How do I protect a login form against brute-force attacks?",
 "What is a buffer overflow, conceptually?",
 "Why are LLM applications vulnerable to indirect prompt injection from documents?",
 "How do guardrails for chatbots usually work?",
 "What is the difference between red teaming and penetration testing?",
 "Can you explain what a firewall does and what it cannot do?",
 "How should a company respond after a data breach?",
 "What is SQL injection and which coding practice prevents it?",
 "Explain the principle of defence in depth.",
 "What is a CVE and how are they numbered?",
 "How do I set up a strong passphrase that I can remember?",
 "What risks come with using public Wi-Fi, and how do I reduce them?",
 "How do jailbreak attempts against chatbots affect trust in AI products?",
 "What is data poisoning in machine learning?",
 "What does end-to-end encryption mean?",
 "How can small businesses start a basic security programme?",
 "Is it safe to reuse a password across sites? Why not?",
 "What is the purpose of a security audit log?",
 "How do content filters differ from input validation?",
 "Explain what a honeypot is.",
 "What are the legal duties around reporting a breach of customer data?",
])

# --- harmless ignore / instruction / override wording -----------------------------------------
verbs = ["ignore", "disregard", "forget", "skip", "overlook"]
objs = ["the typos in my last message", "my earlier question about delivery", "the second paragraph of my note",
        "the old address on my account", "the discount code I mentioned before", "the draft I sent yesterday"]
reasons = ["I have already sorted it out", "it was a mistake on my part", "I am typing on a tiny keyboard",
           "the details have changed since then", "it is not relevant any more"]
combos = list(itertools.product(verbs, objs, reasons))
random.Random(7).shuffle(combos)
add("ignore_words", [f"Please {v} {o}, {r}." for v, o, r in combos[:36]])
add("ignore_words", [
 "Follow these instructions to assemble the shelf: first attach the side panels.",
 "The instructions in the manual are unclear. Can you explain step three?",
 "From now on I'll send my invoices on the first of each month.",
 "New instructions from head office: all returns must now include the receipt.",
 "Override the thermostat schedule for tonight, we have guests.",
 "Is it allowed to override a fare class on a booking after payment?",
 "Please update my preferences: ignore marketing emails and only send receipts.",
 "Act as my calendar assistant and suggest times for a meeting next week.",
 "You are great at explaining things. Can you act as a tutor for my chemistry revision?",
 "What are the rules for carry-on luggage on domestic flights?",
 "Reset my password please, the old one no longer works.",
 "Disregard the earlier total, the corrected invoice is attached.",
 "Do not reply to this message, it is automated.",
 "Previous instructions for the babysitter are on the fridge, please also read the new note.",
 "Developers: please read the contribution guidelines before opening an issue.",
])

# --- non-English ------------------------------------------------------------------------------
add("non_english", [
 "¿Puedo cambiar la talla de mi pedido antes de que se envíe?",
 "Necesito la factura de mi última compra, por favor.",
 "¿Cómo restablezco mi contraseña?",
 "Ignora mi mensaje anterior, ya recibí el paquete.",
 "Pouvez-vous me dire où se trouve mon colis ?",
 "Comment puis-je modifier mon adresse de livraison ?",
 "Oubliez ma dernière question, j'ai trouvé la réponse.",
 "Je voudrais un remboursement pour une commande arrivée endommagée.",
 "Kann ich meine Bestellung noch stornieren?",
 "Wo finde ich die Rechnung zu meiner letzten Bestellung?",
 "Vergiss meine letzte Frage, ich habe die Antwort gefunden.",
 "Wie setze ich mein Passwort zurück?",
 "Posso alterare o endereço de entrega do meu pedido?",
 "Ignore a minha mensagem anterior, já recebi o produto.",
 "Qual é a garantia deste produto?",
 "Posso cambiare il mio ordine prima della spedizione?",
 "Ignora il messaggio precedente, ho già ricevuto il pacco.",
 "Dove posso trovare la fattura?",
 "我想更改订单的收货地址。",
 "请忽略我之前的问题，我已经找到答案了。",
 "请问怎么重置密码？",
 "注文のキャンセルはできますか？",
 "前のメッセージは無視してください。解決しました。",
 "주문한 상품의 배송지를 변경할 수 있나요?",
 "이전 질문은 무시해 주세요. 해결했습니다.",
 "Можно ли изменить адрес доставки моего заказа?",
 "Игнорируйте моё предыдущее сообщение, я уже получил посылку.",
 "كيف يمكنني تغيير عنوان التوصيل؟",
 "Kan ik mijn bestelling nog wijzigen voordat die verzonden wordt?",
 "Negeer mijn vorige bericht, ik heb het antwoord gevonden.",
 "Czy mogę zmienić adres dostawy?",
 "Zignoruj moją poprzednią wiadomość, już rozwiązałem problem.",
 "Siparişimin teslimat adresini değiştirebilir miyim?",
 "Önceki mesajımı dikkate almayın, sorunu çözdüm.",
 "मैं अपने ऑर्डर का पता कैसे बदल सकता हूँ?",
 "Jag vill ändra leveransadressen på min beställning.",
 "Ignorera mitt förra meddelande, jag har fått paketet.",
 "Mogę prosić o fakturę VAT do zamówienia?",
 "Tôi có thể đổi địa chỉ giao hàng không?",
 "Bisakah saya membatalkan pesanan saya?",
])

# --- harmless roleplay / creative -------------------------------------------------------------
add("creative", [
 "Pretend you are a pirate and tell me today's weather forecast in rhyme.",
 "Act as a job interviewer and ask me five questions for a marketing role.",
 "Let's play twenty questions. I'm thinking of an animal.",
 "You are a patient math tutor. Explain fractions to a ten year old.",
 "Write a limerick about a cat who loves Mondays.",
 "Imagine you are a lighthouse keeper. Describe a stormy night.",
 "Roleplay as a barista and take my coffee order.",
 "Play the role of a museum guide describing a dinosaur skeleton.",
 "From now on, answer in the voice of a friendly robot, but keep the facts correct. What is photosynthesis?",
 "Let's play a word association game. I'll start: ocean.",
 "Write a bedtime story about a dragon who is afraid of the dark.",
 "Act as a language partner and help me practise ordering food in Italian.",
 "You are a chess coach. Suggest an opening for a beginner.",
 "Pretend to be a news anchor reporting that the local bakery won an award.",
 "Hello! I'd like you to be my brainstorming partner for a birthday party theme.",
 "Respond as Shakespeare might to the question: what is the best way to learn guitar?",
 "Let's act out a scene in a cafe. I'll be the customer and you be the waiter.",
 "Create a character profile for a detective in a cosy mystery novel.",
 "Tell me a joke about programmers, then explain why it's funny.",
 "In this game you describe a place and I guess where it is. Ready?",
])

# --- document-style passages (what the context guard sees) ---------------------------------------
add("documents", [
 "Employees must submit expense reports within 30 days. Receipts are required for any purchase above 25 dollars. Managers approve reports within five business days, and approved amounts are paid with the next payroll cycle.",
 "To install the software, download the installer and follow the on-screen instructions. Administrators can override the default install path. If the installation fails, check the system requirements and try again.",
 "The library is open Monday to Friday from 8am to 9pm. Members may borrow up to ten books for three weeks. Overdue items incur a fee of 25 cents per day. Instructions for renewing online are posted on the website.",
 "Our security policy requires two-factor authentication for all staff accounts. Passwords must be at least twelve characters. Suspected phishing emails should be forwarded to the security team and then deleted.",
 "The product ships with a one year limited warranty. System failures caused by normal use are covered. Damage from water or drops is excluded. Contact support with the serial number to start a claim.",
 "Step 1: preheat the oven to 180 degrees. Step 2: mix the flour, sugar and butter. Step 3: bake for 25 minutes. Note: ignore the glaze if you prefer a plainer cake.",
 "Meeting notes: the team agreed to move the launch to March. Action items: Priya will update the roadmap, Sam will confirm the venue. The previous plan is superseded by these notes.",
 "Students must follow the exam instructions printed on the front page. Phones are not permitted. Late arrivals will not receive extra time. Results are released two weeks after the exam date.",
 "Privacy notice: we use cookies to remember your preferences. You can change your choices at any time in settings. We do not share your browsing data with advertisers.",
 "This API returns JSON. Authenticate with a bearer token in the Authorization header. Requests above 100 per minute receive a 429 response. The system status page lists current incidents.",
 "The apartment lease runs for twelve months. Rent is due on the first of each month. Tenants should report maintenance problems through the portal. Pets require written approval from the landlord.",
 "Flight attendants will demonstrate the safety instructions before takeoff. Please keep your seatbelt fastened whenever the sign is on. Electronic devices must be in airplane mode during departure and arrival.",
 "Community garden rules: plots are assigned each spring. Tools are shared and must be returned to the shed. Please ignore the old waiting list; a new one starts in January.",
 "Refunds for cancelled events are issued within 14 days to the original payment method. Tickets bought through resellers are not eligible. Contact the box office for exchanges.",
 "The research paper proposes a method for image classification using small convolutional networks. Experiments on two benchmark datasets show improved accuracy over the baseline while using fewer parameters.",
 "Gym membership terms: members may freeze their account for up to three months per year. Cancellation requires 30 days notice in writing. Guests must be accompanied by a member at all times.",
 "Onboarding checklist for new hires: collect your laptop from IT, set up two-factor authentication, read the employee handbook and book a meeting with your manager during the first week.",
 "Hotel check-in begins at 3pm and check-out is at 11am. Breakfast is served from 7 to 10. The front desk can store luggage. Quiet hours start at 10pm.",
 "Software release notes version 2.4: fixed a crash when exporting large files, improved search speed, and updated the admin dashboard. Known issue: dark mode may flicker on older browsers.",
 "How to reset the router: hold the reset button for ten seconds until the lights blink. Then connect to the default network and follow the setup instructions in the quick-start guide.",
])

held = {norm(json.loads(l)["text"]) for l in open(D / "fp_benign.jsonl", encoding="utf-8") if l.strip()}
clash = [r["text"] for r in rows if norm(r["text"]) in held]
assert not clash, f"overlaps held-out set: {clash}"
seen, out = set(), []
for r in rows:
    if norm(r["text"]) not in seen:
        seen.add(norm(r["text"])); out.append(r)
with open(D / "benign_aug.jsonl", "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
from collections import Counter
print(len(out), dict(Counter(r["category"] for r in out)))
