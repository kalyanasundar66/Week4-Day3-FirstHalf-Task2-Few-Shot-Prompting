
import os
from dotenv import load_dotenv

load_dotenv()

# Google Gemini configuration
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "gemini-3.8-flash"
)

# Experiment settings
TEST_TICKET_COUNT = 10
TEMPERATURE = 0

CATEGORIES = [
    "Billing",
    "Technical Support",
    "Account Access",
    "Refund",
    "General Inquiry"
]
