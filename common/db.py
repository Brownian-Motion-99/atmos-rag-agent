# %% Packages
import os

import psycopg
from dotenv import load_dotenv

load_dotenv()


# %% Functions
def get_connection():
    """
    連線到 atmos-rag-agent 自己的 DB

    Parameters
    ----------
    None

    Returns
    -------
    psycopg.connect object

    """
    return psycopg.connect(
        host=os.environ["DB_HOST"],
        port=os.environ["DB_PORT"],
        dbname=os.environ["DB_NAME"],
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
    )
