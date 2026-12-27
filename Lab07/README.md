# Lab07 — RAG-система на базі OWASP

Локальний RAG-асистент із кібербезпеки на базі OWASP Cheat Sheet Series, Ollama та ChromaDB.

## Перший запуск (Windows PowerShell)

1. Встановити Python 3.10+ та Ollama. Запустити Ollama й відкрити термінал у папці `Lab07`.
2. Завантажити моделі та встановити залежності:

   ```powershell
   ollama pull gemma3:4b
   ollama pull bge-m3
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   python rag.py check
   ```

3. Підготувати документи та створити векторну базу даних:

   ```powershell
   python documents.py prepare --download
   python documents.py chunk
   python rag.py index --reset --batch 8
   python rag.py calibrate
   ```

   Якщо `data/docs` вже містить підготовлені документи, першу команду можна пропустити. За результатами калібрування за потреби змінити `MIN_SIMILARITY` у `config.py`.

4. Запустити вебінтерфейс:

   ```powershell
   streamlit run web_app.py
   ```

   Відкрити [http://localhost:8501](http://localhost:8501).

## Повторний запуск

Запустити Ollama та виконати в папці `Lab07`:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run web_app.py
```

Якщо `.venv` знаходиться в батьківській папці, використати `..\.venv\Scripts\Activate.ps1`. Якщо середовище вже активоване, достатньо другої команди. Повторна індексація потрібна лише після зміни документів, моделі ембедингів або параметрів чанкінгу, або якщо індекс відсутній.

## Примітка щодо авторства

Більшу частину коду підготовлено та адаптовано за допомогою ШІ на основі методичних матеріалів. Я не претендую на авторство згенерованого або запозиченого коду.

Джерело документів: [OWASP Cheat Sheet Series](https://github.com/OWASP/CheatSheetSeries), © OWASP Foundation, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
