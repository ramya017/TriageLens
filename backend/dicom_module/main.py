from fastapi import FastAPI, UploadFile, File

from dicom_module.upload import upload_dicom


app = FastAPI(
    title="TriageLens CXR API",
    description="DICOM upload and processing API",
    version="1.0.0"
)


@app.get("/")
async def home():
    return {
        "message": "TriageLens CXR API is running"
    }


@app.post("/upload-dicom")
async def upload_dicom_endpoint(
    file: UploadFile = File(...)
):
    return await upload_dicom(file)
