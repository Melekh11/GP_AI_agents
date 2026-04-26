from fastapi import FastAPI, Body, Header, HTTPException, status
import os
import uuid
import pickle
import traceback
from pydantic import BaseModel
from typing import List, Any
import base64
import numpy
import pandas
import sklearn
import catboost
from dotenv import load_dotenv


PKL_DIR_STORAGE_PATH = "./data/instances/"
DEFAULT_DATA_PATHS = ["./data/raw_airbnb/" + p for p in ["berlin.csv", "florence.csv", "london.csv"]]

defailt_data = []
for filename in DEFAULT_DATA_PATHS:
    df = pandas.read_csv(filename)
    defailt_data.append(df)

# Модели запроса/ответа
class ExecuteRequest(BaseModel):
    execution_code: str
    last_step_result_pkl_file: str


class ExecuteResponse(BaseModel):
    status: str
    result: Any = None
    last_instance_file: str | None = None
    detail: str | None = None

app = FastAPI()
load_dotenv()
APP_KEY = os.getenv("APP_KEY")

def run_execute(code, pkl_filename):

    def extract_object(pkl_filename):
        pkl_path = PKL_DIR_STORAGE_PATH + pkl_filename + ".pkl"
        if not os.path.exists(pkl_path): raise FileNotFoundError(f"no such file as {pkl_path}")
        with open(pkl_path, "rb") as f:
            return pickle.load(f)

    def save_object(obj):
        file_id = "id" + uuid.uuid4().hex[:5]
        filepath = os.path.join(PKL_DIR_STORAGE_PATH, f"{file_id}.pkl")
        with open(filepath, "wb") as f:
            pickle.dump(obj, f)
        return file_id

    local_namespace = globals().copy()
    local_namespace["extract_object"] = extract_object
    local_namespace["save_object"] = save_object

    exec(code, local_namespace)

    if "query_func" not in local_namespace:
        raise NameError("no such function as query_func")
    query_func = local_namespace["query_func"]

    result = query_func(
        default_data=defailt_data,
        last_step_result_pkl_file=pkl_filename,
        save_object=save_object,
        extract_object=extract_object
    )

    if not isinstance(result, dict):
        result = {"result": result}
    if pkl_filename:
        os.remove(PKL_DIR_STORAGE_PATH + pkl_filename + ".pkl")
    return result



@app.post("/execute", response_model=ExecuteResponse)
async def execute(
    execution_code_base_64: str = Body(media_type="text/plain"),
    last_step_result_pkl_file: str = Body(),
    x_secret: str = Body()
):
    pkl_file = last_step_result_pkl_file
    execution_code = base64.b64decode(execution_code_base_64[2:-1]).decode('utf-8')

    if x_secret != APP_KEY:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Неверный секретный ключ"
        )

    try:
        result = run_execute(
            code=execution_code,
            pkl_filename=pkl_file,
        )

        return ExecuteResponse(status="ok", result=result, last_instance_file=result.get("last_instance_file"))
    except Exception as e:
        return ExecuteResponse(status="error", detail=str(e))

