FROM python:3.11-slim

WORKDIR /App

COPY . .

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 7860

CMD ["python", "traductor.py"]