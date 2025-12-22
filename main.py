# HTTP API сервер
from pathlib import Path

from fastapi import FastAPI, HTTPException, File, UploadFile, Header, Depends
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import random
import string

from starlette.middleware.cors import CORSMiddleware

from db import init_db, get_account_by_api_key
from generation_service import process_two_images, process_three_images
from settings import settings

# Создаем папку для результатов
RESULTS_DIR = Path("result/images")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DOCS_DIR = Path("docs")
DOCS_DIR.mkdir(parents=True, exist_ok=True)

# Путь к папке с образцами
SAMPLES_DIR = Path("assets/image/sample")

init_db()


# Генерация случайного имени файла
def generate_random_filename(length=12):
    chars = string.ascii_letters + string.digits
    return ''.join(random.choice(chars) for _ in range(length))


# Получение случайной картинки из папки samples
def get_random_sample_image_path():
    """Возвращает путь к случайной картинке из папки samples"""
    if not SAMPLES_DIR.exists():
        raise FileNotFoundError(f"Samples directory not found: {SAMPLES_DIR}")
    
    # Получаем все файлы изображений из папки
    image_files = [
        f for f in SAMPLES_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png']
    ]
    
    if not image_files:
        raise FileNotFoundError(f"No image files found in {SAMPLES_DIR}")
    
    # Выбираем случайный файл
    random_file = random.choice(image_files)
    
    # Возвращаем имя файла для URL
    return random_file.name


# Проверка токена
async def verify_token(authorization: str = Header(...)):
    # отбрасываем 'Bearer ' (если есть)
    api_key = authorization.replace("Bearer ", "").strip()

    account = get_account_by_api_key(api_key, active=True)

    if not account:
        raise HTTPException(status_code=401, detail="Invalid or inactive API key")

    # Можно вернуть сам account, если потом нужно знать компанию/емейл
    return account


app = FastAPI()
origins = [
    "http://localhost",
    "http://localhost:8080",
    "http://localhost:4200",
    "http://localhost:4000",
    "https://fittingroom-prod.nextry.app",
    "https://api-business.nextry.app"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Монтируем папку result как статический контент
app.mount("/result", StaticFiles(directory="result"), name="result")
app.mount("/doc", StaticFiles(directory="docs", html=True), name="docs")
app.mount("/samples", StaticFiles(directory="assets/image/sample"), name="samples")


@app.post('/process')
async def api_process(
        person: UploadFile = File(...),
        cloth: UploadFile = File(...),
        cloth2: UploadFile = File(None),
        authorized: bool = Depends(verify_token)
):
    """
    POST /process
    Принимает multipart/form-data с двумя или тремя файлами
    - person: обязательный файл (человек/модель)
    - cloth: обязательный файл (первая одежда)
    - cloth2: опциональный файл (вторая одежда)

    Требует заголовок: Authorization: Bearer <api_key>
    Возвращает: JSON с ссылкой на файл
    """
    try:
        # В режиме development возвращаем случайную картинку из samples без генерации
        if settings.mode == "development":
            random_image_name = get_random_sample_image_path()
            file_url = f"/samples/{random_image_name}"
            return JSONResponse(content={"url": file_url, "filename": random_image_name})
        
        # В production режиме выполняем генерацию
        # Читаем байты из загруженных файлов
        person_bytes = await person.read()
        cloth_bytes = await cloth.read()

        if cloth2:
            # Три картинки - одеваем две вещи
            cloth2_bytes = await cloth2.read()
            result_bytes = process_three_images(cloth_bytes, person_bytes, cloth2_bytes)
        else:
            # Две картинки - одеваем одну вещь (как было)
            result_bytes = process_two_images(cloth_bytes, person_bytes)

        # Генерируем случайное имя файла
        filename = f"{generate_random_filename(12)}.png"
        file_path = RESULTS_DIR / filename

        # Сохраняем результат
        with open(file_path, 'wb') as f:
            f.write(result_bytes)

        # Возвращаем ссылку на файл
        file_url = f"/result/images/{filename}"
        return JSONResponse(content={"url": file_url, "filename": filename})

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/health')
async def health():
    return {"status": "ok"}


# https://api-business.nextry.app/docs
if __name__ == "__main__":
    uvicorn.run(
        app,
        host='0.0.0.0',
        port=settings.port)