"""Build the bilingual evaluation set used for LLM-as-a-Judge and automatic metrics.

72 prompts = 3 task types x 2 languages x 12:
  qa            : hand-written factual / explanatory questions with reference answers (ur, en)
  summarization : XL-Sum *test* articles (BBC Urdu / BBC English) with their reference summaries
  translation   : hand-written sentences, en->ur (prompted in English) and ur->en (prompted in Urdu)

`lang` is the language of the prompt, `expected_lang` the language the answer should be in
(differs from `lang` only for translation). Output: eval/eval_prompts.jsonl

Usage: python -m eval.build_eval_prompts
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import write_jsonl  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

QA_EN = [
    ("What causes the seasons on Earth?",
     "Seasons are caused by the tilt of Earth's axis (about 23.5 degrees) relative to its orbit around the Sun. "
     "As Earth orbits, each hemisphere is tilted towards the Sun for part of the year (summer: more direct sunlight, "
     "longer days) and away from it for another part (winter). They are not caused by changes in Earth's distance from the Sun."),
    ("Who wrote the novel \"Pride and Prejudice\", and when was it published?",
     "Pride and Prejudice was written by the English novelist Jane Austen and published in 1813."),
    ("Explain the difference between a virus and a bacterium.",
     "Bacteria are single-celled living organisms that can reproduce on their own and can be treated with antibiotics. "
     "Viruses are much smaller, are not cells, and can only reproduce inside a host's cells; antibiotics do not work on them, "
     "though vaccines and antiviral drugs can."),
    ("What is photosynthesis? Mention its inputs and outputs.",
     "Photosynthesis is the process by which plants, algae and some bacteria use light energy, usually from the Sun, "
     "to make food. Inputs: carbon dioxide, water and light (absorbed by chlorophyll). Outputs: glucose (sugar) and oxygen."),
    ("Why is the sky blue?",
     "Sunlight contains all colours. When it passes through the atmosphere, gas molecules scatter short (blue) wavelengths "
     "much more strongly than long (red) ones - this is Rayleigh scattering - so blue light reaches our eyes from all directions of the sky."),
    ("What is the capital of Australia, and why is it not Sydney?",
     "The capital is Canberra. It was chosen as a compromise because Sydney and Melbourne were rivals for the title; "
     "Canberra was purpose-built between them and became the capital (Parliament moved there in 1927)."),
    ("Give three practical tips to improve sleep quality.",
     "Examples: keep a regular sleep schedule (same bedtime and wake time); avoid screens, caffeine and heavy meals before bed; "
     "keep the bedroom dark, quiet and cool; get daylight and exercise during the day."),
    ("What is the boiling point of water at sea level in Celsius and in Fahrenheit?",
     "At sea level (standard atmospheric pressure) water boils at 100 degrees Celsius, which is 212 degrees Fahrenheit."),
    ("In simple terms, what is inflation in economics?",
     "Inflation is the general rise in prices over time, which means the same amount of money buys fewer goods and services; "
     "the purchasing power of money falls. It is usually measured as the yearly percentage change in a price index such as the CPI."),
    ("Which is the largest planet in our solar system? Mention one notable feature of it.",
     "Jupiter is the largest planet. Notable features include the Great Red Spot (a giant storm larger than Earth), "
     "its strong magnetic field, and its many moons such as Ganymede, the largest moon in the solar system."),
    ("How does a vaccine help the immune system?",
     "A vaccine exposes the immune system to a harmless form or part of a pathogen (weakened/inactivated germ, protein or mRNA instructions). "
     "The body makes antibodies and memory cells, so if the real pathogen infects later, the immune system recognises it and responds quickly."),
    ("State the Pythagorean theorem and give a numerical example.",
     "In a right-angled triangle, the square of the hypotenuse equals the sum of the squares of the other two sides: a^2 + b^2 = c^2. "
     "Example: sides 3 and 4 give a hypotenuse of 5, because 9 + 16 = 25."),
]

QA_UR = [
    ("پاکستان کا قومی شاعر کون ہے؟",
     "پاکستان کے قومی شاعر علامہ محمد اقبال ہیں جنہیں شاعرِ مشرق بھی کہا جاتا ہے۔ انہوں نے اردو اور فارسی میں شاعری کی اور برصغیر کے مسلمانوں کے لیے الگ وطن کا تصور پیش کیا۔"),
    ("پانی کا کیمیائی فارمولا کیا ہے اور اس کا کیا مطلب ہے؟",
     "پانی کا کیمیائی فارمولا H2O ہے، یعنی پانی کے ہر مالیکیول میں ہائیڈروجن کے دو ایٹم اور آکسیجن کا ایک ایٹم ہوتا ہے۔"),
    ("صحت مند رہنے کے لیے تین اچھی عادتیں بتائیں۔",
     "مثلاً: روزانہ ورزش یا پیدل چلنا، متوازن غذا کھانا اور زیادہ پانی پینا، اور رات کو سات سے آٹھ گھنٹے کی پوری نیند لینا۔ تمباکو نوشی سے پرہیز بھی ضروری ہے۔"),
    ("دریائے سندھ کہاں سے نکلتا ہے اور کہاں گرتا ہے؟",
     "دریائے سندھ تبت میں مانسرور جھیل کے قریب سے نکلتا ہے، بھارت کے لداخ اور پھر پورے پاکستان سے گزرتا ہوا صوبہ سندھ میں ٹھٹھہ کے قریب بحیرۂ عرب میں گرتا ہے۔"),
    ("سورج گرہن کیوں ہوتا ہے؟",
     "سورج گرہن اس وقت ہوتا ہے جب چاند زمین اور سورج کے درمیان آ جاتا ہے اور اس کا سایہ زمین پر پڑتا ہے، جس سے سورج کی روشنی جزوی یا مکمل طور پر چھپ جاتی ہے۔ یہ صرف نئے چاند کے وقت ہوتا ہے۔"),
    ("کمپیوٹر میں سی پی یو کا کیا کام ہے؟",
     "سی پی یو (سینٹرل پروسیسنگ یونٹ) کمپیوٹر کا دماغ ہے۔ یہ پروگراموں کی ہدایات پر عمل کرتا ہے، حسابی و منطقی کام انجام دیتا ہے اور کمپیوٹر کے باقی حصوں کو کنٹرول کرتا ہے۔"),
    ("قائداعظم محمد علی جناح کب اور کہاں پیدا ہوئے؟",
     "قائداعظم محمد علی جناح 25 دسمبر 1876 کو کراچی میں پیدا ہوئے۔"),
    ("ذیابیطس کیا ہے؟ آسان الفاظ میں بتائیں۔",
     "ذیابیطس (شوگر) ایک بیماری ہے جس میں خون میں شکر (گلوکوز) کی مقدار زیادہ رہتی ہے، کیونکہ جسم یا تو انسولین کافی نہیں بناتا یا انسولین کو صحیح طرح استعمال نہیں کر پاتا۔ اس کا علاج خوراک، ورزش اور دواؤں یا انسولین سے کیا جاتا ہے۔"),
    ("زمین سورج کے گرد ایک چکر کتنے دنوں میں مکمل کرتی ہے؟",
     "زمین سورج کے گرد ایک چکر تقریباً 365 دن اور 6 گھنٹے (365.25 دن) میں مکمل کرتی ہے۔ اسی لیے ہر چار سال بعد لیپ کا سال 366 دن کا ہوتا ہے۔"),
    ("اردو زبان کی ابتدا کے بارے میں مختصراً بتائیں۔",
     "اردو برصغیر میں پیدا ہوئی۔ یہ مقامی ہندوی/کھڑی بولی پر فارسی، عربی اور ترکی الفاظ کے اثر سے بنی، خاص طور پر مغلیہ دور میں لشکروں اور بازاروں میں پروان چڑھی، اسی لیے اسے لشکری زبان بھی کہا جاتا ہے۔ یہ فارسی-عربی رسم الخط (نستعلیق) میں لکھی جاتی ہے۔"),
    ("بارش کیسے ہوتی ہے؟",
     "سورج کی گرمی سے سمندروں اور دریاؤں کا پانی بخارات بن کر اوپر اٹھتا ہے۔ اونچائی پر ٹھنڈا ہو کر یہ بخارات پانی کے ننھے قطروں میں بدل کر بادل بناتے ہیں۔ جب قطرے آپس میں مل کر بھاری ہو جاتے ہیں تو بارش کی صورت میں زمین پر گرتے ہیں۔"),
    ("پاکستان کا سب سے بلند پہاڑ کون سا ہے؟",
     "پاکستان کا سب سے بلند پہاڑ کے ٹو ہے جس کی اونچائی تقریباً 8611 میٹر ہے۔ یہ قراقرم کے سلسلے میں واقع ہے اور ماؤنٹ ایورسٹ کے بعد دنیا کی دوسری بلند ترین چوٹی ہے۔"),
]

EN_TO_UR = [
    ("The weather is very pleasant today.", "آج موسم بہت خوشگوار ہے۔"),
    ("Please close the door when you leave the room.", "کمرے سے جاتے وقت براہِ کرم دروازہ بند کر دیں۔"),
    ("Education is the key to a better future.", "تعلیم بہتر مستقبل کی کنجی ہے۔"),
    ("My brother works at a hospital in Lahore.", "میرا بھائی لاہور کے ایک ہسپتال میں کام کرتا ہے۔"),
    ("We should drink at least eight glasses of water every day.", "ہمیں روزانہ کم از کم آٹھ گلاس پانی پینا چاہیے۔"),
    ("The train will leave the station at seven o'clock in the morning.", "ٹرین صبح سات بجے اسٹیشن سے روانہ ہوگی۔"),
    ("She has been learning to play the guitar for two years.", "وہ دو سال سے گٹار بجانا سیکھ رہی ہے۔"),
    ("Reading books improves our vocabulary and imagination.", "کتابیں پڑھنے سے ہمارے ذخیرۂ الفاظ اور تخیل میں اضافہ ہوتا ہے۔"),
    ("The government announced new measures to control inflation.", "حکومت نے مہنگائی پر قابو پانے کے لیے نئے اقدامات کا اعلان کیا۔"),
    ("Can you tell me the way to the nearest pharmacy?", "کیا آپ مجھے قریب ترین فارمیسی کا راستہ بتا سکتے ہیں؟"),
    ("Climate change is causing glaciers in the north to melt faster.", "موسمیاتی تبدیلی کی وجہ سے شمال کے گلیشیئر تیزی سے پگھل رہے ہیں۔"),
    ("If you work hard, you will definitely succeed.", "اگر آپ محنت کریں گے تو ضرور کامیاب ہوں گے۔"),
]

UR_TO_EN = [
    ("میں کل صبح بازار جاؤں گا۔", "I will go to the market tomorrow morning."),
    ("بچے پارک میں کرکٹ کھیل رہے ہیں۔", "The children are playing cricket in the park."),
    ("یہ کتاب بہت دلچسپ ہے، آپ بھی ضرور پڑھیں۔", "This book is very interesting; you should definitely read it too."),
    ("ہمارے گاؤں میں بجلی کئی گھنٹوں سے بند ہے۔", "The electricity in our village has been out for several hours."),
    ("امی نے آج رات کے کھانے میں بریانی بنائی ہے۔", "Mother has made biryani for dinner tonight."),
    ("صحت دولت سے زیادہ قیمتی ہے۔", "Health is more valuable than wealth."),
    ("اسلام آباد پاکستان کا دارالحکومت ہے۔", "Islamabad is the capital of Pakistan."),
    ("امتحان کی تیاری کے لیے مجھے مزید وقت چاہیے۔", "I need more time to prepare for the exam."),
    ("ڈاکٹر نے مریض کو آرام کرنے کا مشورہ دیا۔", "The doctor advised the patient to rest."),
    ("سردیوں میں پہاڑوں پر برف باری ہوتی ہے۔", "It snows in the mountains in winter."),
    ("کیا آپ مجھے بتا سکتے ہیں کہ اسٹیشن کتنا دور ہے؟", "Can you tell me how far the station is?"),
    ("ٹیکنالوجی نے ہماری زندگی کو آسان بنا دیا ہے۔", "Technology has made our lives easier."),
]

SUMM_PROMPT = {
    "en": "Summarize the following news article in 2-3 sentences.\n\n{article}",
    "ur": "مندرجہ ذیل خبر کا دو سے تین جملوں میں خلاصہ لکھیں۔\n\n{article}",
}
TRANS_PROMPT = {
    "en": "Translate the following English sentence into Urdu:\n{src}",
    "ur": "مندرجہ ذیل جملے کا انگریزی میں ترجمہ کریں:\n{src}",
}


def xlsum_items(lang_name, lang, n, seed=7, min_words=120, max_words=320):
    from datasets import load_dataset
    d = load_dataset("csebuetnlp/xlsum", revision="refs/convert/parquet",
                     data_files={"test": f"{lang_name}/test/0000.parquet"})["test"]
    idx = list(range(len(d)))
    random.Random(seed).shuffle(idx)
    out = []
    for i in idx:
        r = d[i]
        nw = len(r["text"].split())
        if min_words <= nw <= max_words and len(r["summary"].split()) >= 10:
            out.append(r)
        if len(out) == n:
            break
    return out


def main():
    rows = []
    for i, (q, a) in enumerate(QA_EN):
        rows.append(dict(id=f"qa_en_{i:02d}", category="qa", lang="en", expected_lang="en", prompt=q, reference=a))
    for i, (q, a) in enumerate(QA_UR):
        rows.append(dict(id=f"qa_ur_{i:02d}", category="qa", lang="ur", expected_lang="ur", prompt=q, reference=a))
    for lang, lang_name in (("en", "english"), ("ur", "urdu")):
        for i, r in enumerate(xlsum_items(lang_name, lang, 12)):
            rows.append(dict(id=f"sum_{lang}_{i:02d}", category="summarization", lang=lang, expected_lang=lang,
                             prompt=SUMM_PROMPT[lang].format(article=r["text"].strip()),
                             reference=r["summary"].strip(), source=f"XL-Sum test {r['id']}"))
    for i, (s, t) in enumerate(EN_TO_UR):
        rows.append(dict(id=f"tr_en2ur_{i:02d}", category="translation", lang="en", expected_lang="ur",
                         prompt=TRANS_PROMPT["en"].format(src=s), reference=t, source_text=s))
    for i, (s, t) in enumerate(UR_TO_EN):
        rows.append(dict(id=f"tr_ur2en_{i:02d}", category="translation", lang="ur", expected_lang="en",
                         prompt=TRANS_PROMPT["ur"].format(src=s), reference=t, source_text=s))
    write_jsonl(os.path.join(HERE, "eval_prompts.jsonl"), rows)
    from collections import Counter
    print(len(rows), Counter((r["category"], r["lang"]) for r in rows))


if __name__ == "__main__":
    main()
