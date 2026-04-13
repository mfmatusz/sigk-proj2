import os
import requests
import zipfile

def download_file_from_google_drive(id, destination):
    URL = "https://docs.google.com/uc?export=download"
    session = requests.Session()
    response = session.get(URL, params={'id': id}, stream=True)
    token = get_confirm_token(response)
    if token:
        params = {'id': id, 'confirm': token}
        response = session.get(URL, params=params, stream=True)
    save_response_content(response, destination)    

def get_confirm_token(response):
    for key, value in response.cookies.items():
        if key.startswith('download_warning'):
            return value
    return None

def save_response_content(response, destination):
    CHUNK_SIZE = 32768
    with open(destination, "wb") as f:
        for chunk in response.iter_content(CHUNK_SIZE):
            if chunk: 
                f.write(chunk)

file_id = '1bxr7TyHEznXid7gOksk2n2M79wp2iThz'
destination = 'data/dataset.zip'

print("Pobieranie datasetu z Google Drive... Proszę czekać.")
if not os.path.exists('data'):
    os.makedirs('data')

if not os.path.exists(destination):
    download_file_from_google_drive(file_id, destination)
    print("Pobieranie zakończone.")
else:
    print("Plik już istnieje. Pomijam pobieranie.")

print("Wypakowywanie archiwum...")
try:
    with zipfile.ZipFile(destination, 'r') as zip_ref:
        zip_ref.extractall('data/')
    print("Wypakowywanie zakończone. Możesz obejrzeć folder data/")
except Exception as e:
    print(f"Błąd podczas wypakowywania: {e}")
