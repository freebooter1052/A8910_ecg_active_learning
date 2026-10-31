import wfdb
import os

# Create a local directory
dl_dir = os.path.join(os.getcwd(), 'mitdb_local')
os.makedirs(dl_dir, exist_ok=True)

print("Downloading MIT-BIH dataset locally...")
# This will download all records to your local folder
wfdb.dl_database('mitdb', dl_dir=dl_dir)
print("Download complete!")