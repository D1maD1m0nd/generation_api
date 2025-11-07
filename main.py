# HTTP API сервер
from pathlib import Path

from fastapi import FastAPI, HTTPException, File, UploadFile, Header, Depends
from fastapi.responses import Response, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import random
import string

from starlette.middleware.cors import CORSMiddleware

from generation_service import process_two_images
from settings import settings

# Создаем папку для результатов
RESULTS_DIR = Path("result/images")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Генерация случайного имени файла
def generate_random_filename(length=12):
    chars = string.ascii_letters + string.digits
    return ''.join(random.choice(chars) for _ in range(length))

# Проверка токена
async def verify_token(authorization: str = Header(...)):
    if authorization != f"Bearer {settings.api_key}":
        raise HTTPException(status_code=401, detail="Invalid API key")
    return True

app = FastAPI()
origins = [
    "http://localhost",
    "http://localhost:8080",
    "http://localhost:4200",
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

@app.post('/process')
async def api_process(
    image1: UploadFile = File(...), 
    image2: UploadFile = File(...),
    authorized: bool = Depends(verify_token)
):
    """
    POST /process
    Принимает multipart/form-data с двумя файлами: image1 и image2
    Требует заголовок: Authorization: Bearer <api_key>
    Возвращает: JSON с ссылкой на файл
    """
    try:
        # Читаем байты из загруженных файлов
        img1_bytes = await image1.read()
        img2_bytes = await image2.read()
        
        # Обработка
        result_bytes = process_two_images(img1_bytes, img2_bytes)
        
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

@app.get('/ping')
async def ping():
    return "pong"

if __name__ == "__main__":
    print("🚀 Запуск API сервера на порту 80...")
    uvicorn.run(app, host='0.0.0.0', port=80)