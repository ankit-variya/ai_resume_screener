python -m venv venv
 venv/bin/activate
pip install -r requirements.txt
python train_model.py

uvicorn api:app --reload

    