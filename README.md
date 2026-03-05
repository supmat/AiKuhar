# AI Kuhar - Tjedni Planer Obroka

**AI Kuhar** je interaktivna web aplikacija izgrađena pomoću [Streamlita](https://streamlit.io/) koja koristi OpenAI za generiranje personaliziranih tjednih planova za ručak, fokusirajući se na hrvatsku domaću kuhinju.

Aplikacija uči iz vaših navika pomoću lokalne vektorske baze podataka (ChromaDB) kako bi izbjegla ponavljanje jela i prilagodila se vašim preferencijama.

## Mogućnosti

- **Generiranje tjednih menija**: Stvara detaljan plan obroka od ponedjeljka do nedjelje uz pomoć AI-ja, pazeći na raznolikost i brzu pripremu (60-90 minuta).
- **Pametna povijest (ChromaDB)**: Pamti što ste jeli u zadnja 3 tjedna te sprječava ponavljanje istih ili vrlo sličnih jela.
- **Lista preferencija**:
  -  **Green lista**: Namirnice i jela koja obožavate (AI će ih češće uključivati u plan).
  -  **Black lista**: Namirnice i jela koja ne volite (AI ih strogo izbjegava).
- **Interaktivno praćenje**:
  - Zabilježite kada pojedete jelo
  - Jednim klikom dodajte jelo u omiljene (like) ili na crnu listu (dislike).
- **Shopping lista**: Automatski generira popis za kupovinu na temelju predloženog menija.
- **Upornost podataka**: Vaš trenutni plan i postavke sigurno su spremljeni lokalno u JSON obliku, tako da preživljavaju ponovno pokretanje aplikacije.

## Tehnologije

- **Python 3**
- **Streamlit**: Web sučelje
- **OpenAI API**: Za generiranje kulinarskih prijedloga
- **ChromaDB**: Za spremanje i vektorsko pretraživanje povijesti jela
- **dotenv**: Za sigurno učitavanje API ključeva

### Instalacija 

Instalirajte potrebne biblioteke pokretanjem sljedeće naredbe:

```bash
pip install streamlit ollama chromadb pandas python-dotenv openai
```

### Konfiguracija okruženja

U glavnoj mapi projekta kreirajte `.env` datoteku i dodajte svoj OpenAI API ključ:

```env
OPENAI_API_KEY=sk-vas-tajni-api-kljuc
```

### Pokretanje aplikacije

Za pokretanje sučelja u vašem pregledniku, u terminalu unesite:

```bash
streamlit run weekly_menu.py
```

## Struktura podataka

Aplikacija automatski kreira sljedeće resurse u svojoj mapi:
* `chroma_db/` - Mapa u koju se sprema vektorska baza nedavnih obroka
* `user_prefs.json` - Ovdje se spremaju vaše *Green* i *Black* liste
* `active_weekly_plan.json` - Datoteka koja čuva vaš trenutni tjedni plan kako se ne bi izgubio zatvaranjem aplikacije