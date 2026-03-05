import streamlit as st
import ollama
import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
import json
import pandas as pd
import os
from datetime import datetime
from dotenv import load_dotenv
import openai

# --- KONFIGURACIJA ---
# Preporuka: Spremi API ključ u .env datoteku ili streamlit secrets
# Ovdje ga unosimo direktno za potrebe primjera (PAZI: ne dijeli ovaj kod javno s ključem)

# load_dotenv()
# client = openai.OpenAI()

# --- BACKEND LOGIKA: CHROMA DB I PREFERENCIJE ---
load_dotenv()
client = openai.OpenAI()

class MealBrain:
    def __init__(self):
        # Inicijalizacija Vektorske baze (sprema se lokalno u mapu ./chroma_db)
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        # Kolekcija za povijest jela
        self.collection = self.chroma_client.get_or_create_collection(name="meal_history")

        # Datoteka za preferencije (Black/Green lista)
        self.prefs_file = "user_prefs.json"
        self.active_plan_file = "active_weekly_plan.json"
        self.load_prefs()

    def load_prefs(self):
        if os.path.exists(self.prefs_file):
            with open(self.prefs_file, 'r', encoding='utf-8') as f:
                self.prefs = json.load(f)
        else:
            self.prefs = {"green_list": [], "black_list": []}

    def save_prefs(self):
        with open(self.prefs_file, 'w', encoding='utf-8') as f:
            json.dump(self.prefs, f, ensure_ascii=False, indent=4)

    def add_preference(self, item, type="green"):
        # Ukloni iz suprotne liste ako postoji
        opposite = "black_list" if type == "green_list" else "green_list"
        if item in self.prefs[opposite]:
            self.prefs[opposite].remove(item)
            
        if item not in self.prefs[type]:
            self.prefs[type].append(item)
            self.save_prefs()

    # --- Spremanje/Učitavanje Aktivnog plana (da preživi refresh) ---
    def save_active_plan(self, plan):
        with open(self.active_plan_file, "w", encoding='utf-8') as f:
            json.dump(plan, f, ensure_ascii=False, indent=4)

    def load_active_plan(self):
        if os.path.exists(self.active_plan_file):
            with open(self.active_plan_file, "r", encoding='utf-8') as f:
                return json.load(f)
        return None

    def get_recent_meals_context(self):
        # Dohvati zadnjih 21 unos iz baze (zadnja 3 tjedna) da AI zna što NE kuhati
        count = self.collection.count()
        if count == 0:
            return "Nema povijesti (prvi tjedan)."
        
        # Dohvati sve i sortiraj po datumu silazno
        results = self.collection.get(include=["documents", "metadatas"])
        if not results['documents']:
            return "Nema povijesti (prvi tjedan)."
            
        docs_with_meta = list(zip(results['documents'], results['metadatas']))
        # Sortiraj od najnovijeg prema najstarijem
        docs_with_meta.sort(key=lambda x: x[1].get('date', ''), reverse=True)
        
        # Uzmi najnovijih 21 (3 tjedna * 7 dana = 21 ručak)
        recent_docs = [doc for doc, meta in docs_with_meta[:21]]
        
        history_text = ", ".join(recent_docs)
        return history_text

    def save_meal_to_history(self, meal_name, description, day):
        # Spremi JEDNO pojedeno jelo u vektorsku bazu
        timestamp = datetime.now().isoformat()
        unique_id = f"{day}_{timestamp}"
        
        # Spremamo kombinaciju imena i opisa za bolji kontekst
        document_text = f"{meal_name}: {description}"
        
        self.collection.add(
            ids=[unique_id],
            documents=[document_text],
            metadatas=[{"date": timestamp, "day": day, "type": "eaten"}]
        )

    def save_week_to_history(self, plan_data):
        # ... (zadržavamo staru metodu za svaki slučaj, ali je nećemo zvati automatski)
        ids = []
        documents = []
        metadatas = []
        
        timestamp = datetime.now().isoformat()
        
        for dan, obroci in plan_data.items():
            # Fokusiramo se na Ručak i Večeru za povijest            
            opis_jela = f"{obroci.get('Ručak', '')}"

            if opis_jela:
                ids.append(f"{dan}_{timestamp}")
                documents.append(opis_jela)
                metadatas.append({"date": timestamp, "day": dan})
            
        if documents:
            self.collection.add(ids=ids, documents=documents, metadatas=metadatas)

    def generate_plan(self):
        history = self.get_recent_meals_context()
        green_list = ", ".join(self.prefs['green_list'])
        black_list = ", ".join(self.prefs['black_list'])
        # print("history je ", history)
        # primjeri_jela = """
        #     Piletina s mlincima, Grah i varivo, Bolonjez tjestenina, Rižoto od gljiva, 
        #     Pečena svinjetina s krumpirom, Punjene paprike, Sarma, Čobanac, 
        #     Pohana piletina i rizi-bizi, Riba na gradele s blitvom, Lazanje, 
        #     Musaka od krumpira, Varivo od leće, Tortilje s piletinom, Krvavice i kiselo zelje,
        #     Gulaš s njokima, Kelj varivo s faširancima, Zagrebački odrezak.
        #     """
        
        # PRIMJERI DOBRIH JELA (KORISTI OVO KAO BAZU):
        #  {primjeri_jela}
        prompt = f"""
        Ti si vrhunski nutricionist i kuhar specijaliziran za hrvatsku domaću kuhinju.
        ZADATAK: Kreiraj detaljan i zdrav tjedni plan za ručkove. Ručak treba biti konkretan (glavno jelo + prilog + salata/kruh po potrebi) i gotov u roku od 60-90 minuta .

        Korisnici: Par (29 god).
        1. POVIJEST ZADNJA 3 TJEDNA (Jela koja su pojeli nedavno):
           {history}
           -> STROGO ODBACUJ PONAVLJANJE OVIH JELA, ČAK NI SLIČNE VARIJACIJE!
           
        2. GREEN LISTA (Jela/namirnice koje obožavaju - Uključi ih barem 2-3 puta):
           {green_list}
           
        3. BLACK LISTA (Jela/namirnice koje MRZE - STROGO ZABRANJENO):
           {black_list}
           
        Zadatak: Kreiraj tjedni plan za ručak (Pon-Ned).
        STROGA PRAVILA JEZIKA:
        1. Koristi ISKLJUČIVO hrvatski standardni jezik.
        2. ZABRANJENO je koristiti izmišljene riječi ili doslovne prijevode s engleskog (npr. ne postoji "piletina skillet", nego "piletina u tavi").
        3. Ako nisi siguran u naziv jela, koristi najjednostavniji opisni naziv (npr. "Varivo od graha" umjesto "Grah stew").

        PRAVILA ZA JELA:
        1. Jela moraju biti stvarna, ukusna i prepoznatljiva u Hrvatskoj.
        2. Odgovori SAMO validnim JSON formatom.
        3. Ne ponavljaj ista jela u istom tjednu.
        4. Ručak treba biti konkretan (glavno jelo + prilog + salata/kruh po potrebi).
        5. Obavezno uključi ribu barem jednom tjedno.
        
        FORMAT ODGOVORA (mora biti validan JSON):
        {{
            "Ponedjeljak": {{"Ručak": "Točan naziv jela", "Opis": "Detaljan opis jela, ključnih sastojaka i način pripreme (min 20 riječi)", "Savjet": "Kratki nutricionistički savjet"}},
            "Utorak": {{"Ručak": "Točan naziv jela", "Opis": "Detaljan opis jela, ključnih sastojaka i način pripreme (min 20 riječi)", "Savjet": "Kratki nutricionistički savjet"}},
            "Srijeda": {{"Ručak": "Točan naziv jela", "Opis": "Detaljan opis jela, ključnih sastojaka i način pripreme (min 20 riječi)", "Savjet": "Kratki nutricionistički savjet"}},
            "Četvrtak": {{"Ručak": "Točan naziv jela", "Opis": "Detaljan opis jela, ključnih sastojaka i način pripreme (min 20 riječi)", "Savjet": "Kratki nutricionistički savjet"}},
            "Petak": {{"Ručak": "Točan naziv jela", "Opis": "Detaljan opis jela, ključnih sastojaka i način pripreme (min 20 riječi)", "Savjet": "Kratki nutricionistički savjet"}},
            "Subota": {{"Ručak": "Točan naziv jela", "Opis": "Detaljan opis jela, ključnih sastojaka i način pripreme (min 20 riječi)", "Savjet": "Kratki nutricionistički savjet"}},
            "Nedjelja": {{"Ručak": "Točan naziv jela", "Opis": "Detaljan opis jela, ključnih sastojaka i način pripreme (min 20 riječi)", "Savjet": "Kratki nutricionistički savjet"}},
            "Shopping_Lista": ["namirnica 1", "namirnica 2"]
        }}
        """
        response = client.chat.completions.create(
            model="gpt-4o", # ili gpt-3.5-turbo
            messages=[{"role": "system", "content": prompt}],
            temperature=0.7
        )
        # response = client.chat.completions.create(
        #     model="gpt-4o", # ili gpt-3.5-turbo
        #     messages=[{"role": "system", "content": prompt}],
        #     temperature=0.7
        # )
        
        # content = response.choices[0].message.content
        # # Čišćenje ako AI slučajno vrati markdown
        # content = content.replace("```json", "").replace("```", "").strip()
        
        
        content = response.choices[0].message.content
        # Čišćenje ako AI slučajno vrati markdown
        content = content.replace("```json", "").replace("```", "").strip()
        
        # print("Model odgovorio:", content) # Debug u terminalu
        
        return json.loads(content)

# --- FRONTEND: STREAMLIT ---

st.set_page_config(page_title="AI Kuhar", layout="wide")
st.title("🍽️ Moj AI Kuhar")

# Inicijalizacija klase (Singleton u session state-u)
if 'brain' not in st.session_state:
    st.session_state.brain = MealBrain()
# Učitaj spremljeni plan pri pokretanju
if 'current_plan' not in st.session_state:
    saved_plan = st.session_state.brain.load_active_plan()
    if saved_plan:
        st.session_state.current_plan = saved_plan
        st.session_state.shopping_list = saved_plan.get("Shopping_Lista", [])

# Kreiranje tabova
tab1, tab2, tab3 = st.tabs(["📅 Generiraj Tjedan", "🛒 Shopping Lista", "❤️ Preferencije"])

with tab1:
    st.header("Tjedni Plan")
    
    if st.button("Složi novi meni za ovaj tjedan ✨"):
        with st.spinner("AI analizira povijest i tvoje želje..."):
            try:
                plan = st.session_state.brain.generate_plan()

                st.session_state.current_plan = plan # Spremi u session da ne nestane
                st.session_state.brain.save_active_plan(plan)

                # Odvoji shopping listu od dana
                shopping = plan.get("Shopping_Lista", [])
                st.session_state.shopping_list = shopping
                # print("Shopping lista:", shopping)
                
                # Automatsko spremanje UKLONJENO - sada korisnik ručno potvrđuje što je pojeo
                # st.session_state.brain.save_week_to_history(plan)

                st.success("Meni generiran! Možeš ga uređivati dolje.")
                st.rerun()
                
            except Exception as e:
                st.error(f"Došlo je do greške: {e}")
                st.warning("Pokušaj ponovno, manji modeli se ponekad zbune.")

    # Prikaz plana
    if 'current_plan' in st.session_state:
        plan_data = st.session_state.current_plan
        
        # Prikaz kao kartice
        # Prikaz kao kartice
        # Fix za mobile: Renderiramo red po red da se dani ne isprepleću
        days = [k for k in plan_data.keys() if k != "Shopping_Lista"]
        
        for i in range(0, len(days), 3):
            cols = st.columns(3)
            batch_days = days[i:i+3]
            
            for idx, dan in enumerate(batch_days):
                obroci = plan_data[dan]
                with cols[idx]:
                    st.subheader(f"📍 {dan}")
                    
                    # EDIT MODE: Input polja umjesto samo teksta
                    # Ključevi moraju biti jedinstveni za svaki widget
                    new_meal_name = st.text_input(
                        "Ručak", 
                        value=obroci.get('Ručak', ''), 
                        key=f"meal_name_{dan}"
                    )
                    
                    new_meal_desc = st.text_area(
                        "Opis", 
                        value=obroci.get('Opis', ''), 
                        height=100,
                        key=f"meal_desc_{dan}"
                    )

                    # Ažuriraj stanje ako je promijenjeno (ovo se događa pri rerunu, 
                    # ali s obzirom da su value vezani za obroci, trebamo paziti 
                    # da ne pregazimo promjene. Streamlit widgeti vraćaju trenutnu vrijednost.)
                    
                    # Ažuriramo 'current_plan' BEZ reruna odmah, tek kad user klikne nešto ili kuca
                    st.session_state.current_plan[dan]['Ručak'] = new_meal_name
                    st.session_state.current_plan[dan]['Opis'] = new_meal_desc
                    st.session_state.brain.save_active_plan(st.session_state.current_plan)

                    if 'Savjet' in obroci:
                         st.info(f"💡 {obroci.get('Savjet', '')}")
                    
                    
                    col_eat, col_like, col_hate = st.columns(3)

                    # Check statuses
                    is_eaten = obroci.get('eaten', False)
                    is_in_green = new_meal_name in st.session_state.brain.prefs['green_list']
                    is_in_black = new_meal_name in st.session_state.brain.prefs['black_list']
                    
                    # Gumb POJEDENO
                    if col_eat.button("✅ Pojedeno", key=f"eaten_{dan}", disabled=is_eaten):
                        # Spremi u povijest (ChromaDB)
                        st.session_state.brain.save_meal_to_history(new_meal_name, new_meal_desc, dan)
                        
                        # Save state
                        st.session_state.current_plan[dan]['eaten'] = True
                        st.session_state.brain.save_active_plan(st.session_state.current_plan)
                        
                        st.toast(f"Zabilježeno da je pojedeno: {new_meal_name}!")
                        st.rerun()
                    
                    # Feedback gumbi
                    if col_like.button("👍", key=f"like_{dan}", disabled=is_in_green):
                        st.session_state.brain.add_preference(new_meal_name, "green_list")
                        st.toast(f"Dodano u omiljeno: {new_meal_name}")
                        st.rerun()
                        
                    if col_hate.button("👎", key=f"dislike_{dan}", disabled=is_in_black):
                        st.session_state.brain.add_preference(new_meal_name, "black_list")
                        st.toast(f"Dodano na crnu listu: {new_meal_name}")
                        st.rerun()
                    
                    st.divider()

with tab2:
    st.header("Lista za kupovinu")
    if 'shopping_list' in st.session_state:
        for i, item in enumerate(st.session_state.shopping_list):
            st.checkbox(item, key=f"shop_item_{i}")
    else:
        st.info("Prvo generiraj meni u prvom tabu!")

with tab3:
    st.header("Tvoje Postavke")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🟢 Green Lista (Favoriti)")
        st.write(st.session_state.brain.prefs['green_list'])
        new_fav = st.text_input("Dodaj favorita:")
        if st.button("Dodaj u Green"):
            st.session_state.brain.add_preference(new_fav, "green_list")
            st.rerun()

    with col2:
        st.markdown("### ⚫ Black Lista (Zabranjeno)")
        st.write(st.session_state.brain.prefs['black_list'])
        new_hate = st.text_input("Dodaj zabranjeno:")
        if st.button("Dodaj u Black"):
            st.session_state.brain.add_preference(new_hate, "black_list")
            st.rerun()
            
    st.markdown("---")
    st.markdown("### 🧠 Stanje AI Memorije")
    st.caption("Ovo su zadnji podaci iz vektorske baze koje AI koristi za kontekst:")
    st.text(st.session_state.brain.get_recent_meals_context())