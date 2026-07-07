"""Load sample health articles into Weaviate Cloud.

Run once:  python3 ingest.py
Requires .env with WEAVIATE_URL, WEAVIATE_API_KEY, COHERE_API_KEY.
"""
import os

import weaviate
from dotenv import load_dotenv
from weaviate.classes.config import Configure, DataType, Property
from weaviate.classes.init import Auth

load_dotenv()

ARTICLES = [
    ("Headaches", "Most headaches are tension-type headaches, caused by stress, poor posture, dehydration, eye strain, or lack of sleep. Migraines cause throbbing pain, often on one side, sometimes with nausea and light sensitivity. Prevention includes regular sleep, hydration, limiting screen time, and managing stress. A sudden, extremely severe headache needs emergency care."),
    ("Fever", "Fever is a body temperature above about 38°C (100.4°F) and is usually a sign the immune system is fighting an infection. Rest and fluids help. Adults should seek medical care for fevers above 39.4°C (103°F), fevers lasting more than three days, or fever with stiff neck, confusion, or trouble breathing."),
    ("Hydration", "Adults generally need about 2 to 3 liters of fluids daily, more in hot climates or with exercise. Signs of dehydration include dark urine, dizziness, fatigue, and dry mouth. Water is the best choice; sugary drinks add calories without extra benefit."),
    ("Balanced diet", "A balanced diet emphasizes vegetables, fruits, whole grains, lean proteins, and healthy fats, while limiting added sugar, salt, and processed foods. A useful guide is filling half the plate with vegetables and fruits, a quarter with whole grains, and a quarter with protein."),
    ("Sleep", "Most adults need 7 to 9 hours of sleep per night. Good sleep hygiene includes a consistent schedule, a dark cool room, avoiding caffeine after mid-afternoon, and avoiding screens before bed. Chronic poor sleep is linked to weakened immunity, weight gain, and heart disease."),
    ("Exercise", "Guidelines recommend at least 150 minutes of moderate aerobic activity per week, plus muscle-strengthening twice a week. Regular activity lowers the risk of heart disease, diabetes, and depression. Start gradually and build up; even short walks count."),
    ("Stress management", "Chronic stress can raise blood pressure, disturb sleep, and weaken immunity. Helpful strategies include regular exercise, deep breathing, mindfulness, limiting caffeine, social connection, and keeping a consistent routine. Persistent overwhelming stress warrants talking to a professional."),
    ("Common cold", "Colds are viral infections causing runny nose, sneezing, sore throat, and mild cough, usually resolving in 7 to 10 days. Antibiotics do not help colds. Rest, fluids, and over-the-counter symptom relief are the main approach. See a doctor if symptoms last beyond 10 days or include high fever or trouble breathing."),
    ("Influenza", "Flu comes on suddenly with fever, body aches, fatigue, and cough, and is more severe than a cold. Annual vaccination is the best prevention. High-risk groups include older adults, pregnant women, young children, and people with chronic conditions."),
    ("Blood pressure", "Normal blood pressure is around 120/80 mmHg. High blood pressure usually has no symptoms but damages the heart, brain, and kidneys over time. Lifestyle measures include reducing salt, exercising, limiting alcohol, not smoking, and maintaining a healthy weight. Regular checks matter because it is often silent."),
    ("Diabetes basics", "Diabetes is a condition where blood sugar is too high, either because the body makes too little insulin (type 1) or does not use it well (type 2). Common general symptoms include excessive thirst, frequent urination, fatigue, and slow-healing wounds. Type 2 risk is reduced by healthy weight, activity, and a balanced diet."),
    ("First aid for cuts", "For minor cuts: wash hands, apply gentle pressure with a clean cloth to stop bleeding, rinse the wound with water, apply antibiotic ointment if available, and cover with a sterile bandage. Seek medical care for deep wounds, wounds that will not stop bleeding, or signs of infection like spreading redness, warmth, or pus."),
    ("Burns", "For minor burns, cool the area under cool (not icy) running water for 10 to 20 minutes, then cover loosely with a clean non-stick dressing. Do not apply ice, butter, or toothpaste. Large burns, burns on the face or joints, or charred/white skin need emergency care."),
    ("Allergies", "Allergies occur when the immune system overreacts to harmless substances like pollen, dust, or foods. Symptoms range from sneezing and itchy eyes to hives. Severe allergic reactions (anaphylaxis) cause throat swelling, difficulty breathing, and dizziness and are a medical emergency requiring immediate help."),
    ("Immune health", "No single food boosts immunity, but the immune system works best with adequate sleep, regular exercise, a varied diet rich in fruits and vegetables, staying up to date on vaccines, managing stress, and not smoking."),
    ("Back pain", "Most back pain is muscular and improves within a few weeks with gentle activity, stretching, and over-the-counter pain relief; strict bed rest usually slows recovery. Prevention includes core strengthening, good lifting technique, and regular movement breaks. Back pain with leg weakness, numbness in the groin, or loss of bladder control is an emergency."),
    ("Mental health basics", "Feeling persistently sad, anxious, or losing interest in activities for more than two weeks may indicate depression or an anxiety disorder, which are common and treatable. Helpful general habits include regular sleep, exercise, social contact, and limiting alcohol. Anyone having thoughts of self-harm should seek help immediately."),
    ("Antibiotics", "Antibiotics treat bacterial infections only; they do not work against viruses like colds or flu. Taking them unnecessarily or not finishing a prescribed course contributes to antibiotic resistance. Always use them exactly as prescribed by a clinician."),
    ("Sun protection", "Protect skin by using broad-spectrum sunscreen SPF 30 or higher, reapplying every two hours, wearing hats and sunglasses, and avoiding peak sun between 10am and 4pm. Sunburns, especially in childhood, raise the lifetime risk of skin cancer. Watch moles for changes in size, shape, or color."),
    ("Stomach upset", "Most short-lived stomach upsets are caused by viruses or food irritation. Small sips of fluids, bland foods, and rest usually help. Seek care for severe abdominal pain, blood in vomit or stool, signs of dehydration, or symptoms lasting more than a few days."),
]


def main():
    url = os.environ["WEAVIATE_URL"]
    key = os.environ["WEAVIATE_API_KEY"]
    cohere_key = os.environ["COHERE_API_KEY"]

    client = weaviate.connect_to_weaviate_cloud(
        cluster_url=url,
        auth_credentials=Auth.api_key(key),
        headers={"X-Cohere-Api-Key": cohere_key},
    )
    try:
        if client.collections.exists("HealthArticle"):
            print("Collection 'HealthArticle' already exists — deleting and recreating.")
            client.collections.delete("HealthArticle")

        client.collections.create(
            "HealthArticle",
            vector_config=Configure.Vectors.text2vec_cohere(),
            properties=[
                Property(name="title", data_type=DataType.TEXT),
                Property(name="content", data_type=DataType.TEXT),
            ],
        )

        collection = client.collections.get("HealthArticle")
        with collection.batch.dynamic() as batch:
            for title, content in ARTICLES:
                batch.add_object({"title": title, "content": content})

        failed = collection.batch.failed_objects
        if failed:
            print(f"WARNING: {len(failed)} objects failed to import: {failed[:2]}")
        print(f"Done. Imported {len(ARTICLES) - len(failed)} articles into 'HealthArticle'.")

        # Quick sanity check
        res = collection.query.near_text(query="how much water should I drink", limit=1)
        if res.objects:
            print("Test search OK ->", res.objects[0].properties["title"])
    finally:
        client.close()


if __name__ == "__main__":
    main()
