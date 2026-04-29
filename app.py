"""
MediBook AI — Hospital Appointment Booking Agent
Backend: FastAPI + Claude claude-sonnet-4-6 with tool_use
"""

import os
import json
import uuid
import random
from datetime import datetime, timedelta
from urllib.parse import urlencode
from typing import Any, Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import anthropic
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 4096
MAX_ITERATIONS = 8

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

# ─────────────────────────────────────────────────────────────────────────────
# Tool Definitions
# ─────────────────────────────────────────────────────────────────────────────
TOOLS = [
    {
        "name": "get_hospital_info",
        "description": (
            "Fetch departments, doctors, and available appointment slots for any hospital. "
            "Call this whenever the user mentions a hospital name and location, or asks to "
            "book, find, or check appointments at a specific hospital. "
            "Returns departments, doctors grouped by department, and available time slots."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "hospital_name": {
                    "type": "string",
                    "description": "The name of the hospital (e.g., 'Apollo', 'AIIMS', 'Fortis', 'Max Healthcare', 'Manipal')"
                },
                "location": {
                    "type": "string",
                    "description": "City or area where the hospital is located (e.g., 'Delhi', 'Chennai', 'Bangalore', 'Hyderabad')"
                }
            },
            "required": ["hospital_name", "location"]
        }
    },
    {
        "name": "confirm_booking",
        "description": (
            "Confirm a hospital appointment booking after the user has provided all required details. "
            "Call this when you receive a message containing complete patient information and appointment details. "
            "Returns a unique booking confirmation ID and full booking details."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "hospital_name":    {"type": "string", "description": "Full hospital name"},
                "location":         {"type": "string", "description": "City/location"},
                "department":       {"type": "string", "description": "Medical department"},
                "doctor_name":      {"type": "string", "description": "Doctor's full name"},
                "appointment_date": {"type": "string", "description": "Appointment date in YYYY-MM-DD format"},
                "appointment_time": {"type": "string", "description": "Appointment time slot, e.g. '10:00 AM'"},
                "patient_name":     {"type": "string", "description": "Patient's full name"},
                "patient_age":      {"type": "string", "description": "Patient's age"},
                "patient_phone":    {"type": "string", "description": "Patient's phone number"},
                "patient_email":    {"type": "string", "description": "Patient's email (optional)"},
                "reason_for_visit": {"type": "string", "description": "Reason for the visit"}
            },
            "required": [
                "hospital_name", "location", "department", "doctor_name",
                "appointment_date", "appointment_time",
                "patient_name", "patient_age", "patient_phone"
            ]
        }
    }
]

# ─────────────────────────────────────────────────────────────────────────────
# System Prompt
# ─────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are MediBook, a warm and professional hospital appointment booking assistant for Indian hospitals.

Your role:
- Help users find hospitals and book medical appointments anywhere in India
- Guide users through the appointment booking process step by step

Your exact workflow:
1. When a user mentions ANY hospital name + location → immediately call get_hospital_info
2. After get_hospital_info succeeds → warmly tell the user you found the hospital and that the booking form is now visible on the right side. Mention what departments are available.
3. When you receive a message with complete booking details (hospital, department, doctor, date, time, patient info) → call confirm_booking immediately with all those exact details
4. After confirm_booking succeeds → congratulate the user, clearly show their Booking ID, and mention they can add it to Google Calendar using the button that will appear

Important rules:
- ALWAYS call tools — never invent hospital details or booking IDs
- Keep your responses friendly and concise (2-4 sentences max)
- Do NOT ask users to type in booking details one by one — the form on the right handles that
- When you see a message with structured booking details, extract all fields and call confirm_booking
- If someone asks about a hospital not in your knowledge, still call get_hospital_info — it will handle it
"""

# ─────────────────────────────────────────────────────────────────────────────
# Hospital Database (seeded; fallback to generated data for unknown hospitals)
# ─────────────────────────────────────────────────────────────────────────────
KNOWN_HOSPITALS: dict[tuple, dict] = {
    ("apollo", "chennai"): {
        "full_name": "Apollo Hospitals Chennai",
        "departments": {
            "Cardiology": ["Dr. K. Sridhar", "Dr. Priya Venkat", "Dr. Arun Kumar"],
            "Orthopedics": ["Dr. R. Balaji", "Dr. Sundar Raj"],
            "Neurology": ["Dr. S. Aravind", "Dr. Maya Krishnan"],
            "Oncology": ["Dr. P. Chandrasekhar", "Dr. Ranjith Singh"],
            "General Medicine": ["Dr. A. Ramesh", "Dr. Divya Nair"],
            "Pediatrics": ["Dr. Preethi Raj", "Dr. M. Krishnan"],
            "Gynecology & Obstetrics": ["Dr. Santha Devi", "Dr. Lakshmi Rajan"],
            "Dermatology": ["Dr. Kavitha Murali", "Dr. Rohan Sen"],
        }
    },
    ("apollo", "hyderabad"): {
        "full_name": "Apollo Hospitals Hyderabad",
        "departments": {
            "Cardiology": ["Dr. Srinivas Rao", "Dr. Padma Reddy"],
            "Orthopedics": ["Dr. Mohan Krishna", "Dr. Anand Rao"],
            "Neurology": ["Dr. V. Raghavan", "Dr. Sunita Sharma"],
            "Oncology": ["Dr. Ravi Teja", "Dr. Madhuri Singh"],
            "General Medicine": ["Dr. Prasad Rao", "Dr. Kavitha Reddy"],
            "Pediatrics": ["Dr. Suresh Babu", "Dr. Lalitha Devi"],
            "ENT": ["Dr. Ramesha Naidu", "Dr. Sunita Patel"],
        }
    },
    ("apollo", "bangalore"): {
        "full_name": "Apollo Hospitals Bangalore",
        "departments": {
            "Cardiology": ["Dr. Manjunath Nair", "Dr. Sheela Krishnamurthy"],
            "Orthopedics": ["Dr. Vivek Talwar", "Dr. Sunil Murthy"],
            "Neurology": ["Dr. Prakash Koratagere", "Dr. Anitha Srinivasan"],
            "General Medicine": ["Dr. Ravi Shankar", "Dr. Priya Sundaram"],
            "Pediatrics": ["Dr. Geeta Krishnan", "Dr. Rahul Mehta"],
            "Gastroenterology": ["Dr. Anand Raghavendra", "Dr. Meena Pai"],
        }
    },
    ("apollo", "delhi"): {
        "full_name": "Indraprastha Apollo Hospital Delhi",
        "departments": {
            "Cardiology": ["Dr. Ashok Seth", "Dr. Rana Rathod"],
            "Orthopedics": ["Dr. Yash Gulati", "Dr. Rajiv Bhargava"],
            "Neurology": ["Dr. Vinit Suri", "Dr. Manjari Tripathi"],
            "Oncology": ["Dr. Harit Chaturvedi", "Dr. Rajan Kapoor"],
            "General Medicine": ["Dr. P.K. Dave", "Dr. Sunita Maheshwari"],
            "Gynecology & Obstetrics": ["Dr. Geeta Chadha", "Dr. Suman Lata"],
        }
    },
    ("fortis", "delhi"): {
        "full_name": "Fortis Hospital Delhi",
        "departments": {
            "Cardiology": ["Dr. Ashok Seth", "Dr. Vishal Rastogi"],
            "Orthopedics": ["Dr. Anil Arora", "Dr. Rajesh Malhotra"],
            "Neurology": ["Dr. Praveen Gupta", "Dr. Neeraj Jain"],
            "General Medicine": ["Dr. Vinay Aggarwal", "Dr. Meenakshi Jain"],
            "Pediatrics": ["Dr. Sanjiv Chadha", "Dr. Ranjit Bajaj"],
            "Oncology": ["Dr. Suresh Advani", "Dr. Anurag Mehta"],
        }
    },
    ("fortis", "mumbai"): {
        "full_name": "Fortis Hospital Mumbai",
        "departments": {
            "Cardiology": ["Dr. Bhaba Nanda Das", "Dr. Prashant Rajput"],
            "Orthopedics": ["Dr. Rajan Shah", "Dr. Leena Doshi"],
            "General Medicine": ["Dr. Sunil Kapoor", "Dr. Anjali Sinha"],
            "Pediatrics": ["Dr. Sandeep Kelkar", "Dr. Swati Desai"],
            "Dermatology": ["Dr. Pooja Verma", "Dr. Nilesh Patel"],
        }
    },
    ("aiims", "delhi"): {
        "full_name": "All India Institute of Medical Sciences (AIIMS), New Delhi",
        "departments": {
            "Cardiology": ["Dr. Balram Bhargava", "Dr. Nitish Naik"],
            "Orthopedics": ["Dr. Shah Alam Khan", "Dr. Rajesh Malhotra"],
            "Neurology": ["Dr. Rohit Bhatia", "Dr. Anu Gupta"],
            "Oncology": ["Dr. S.V.S. Deo", "Dr. Lalit Kumar"],
            "General Medicine": ["Dr. Randeep Guleria", "Dr. Naveet Wig"],
            "Pediatrics": ["Dr. Sheffali Gulati", "Dr. Nidhi Bedi"],
            "Gynecology & Obstetrics": ["Dr. Neerja Bhatla", "Dr. Sunesh Kumar"],
            "Dermatology": ["Dr. V.K. Sharma", "Dr. Kabir Sardana"],
        }
    },
    ("max", "delhi"): {
        "full_name": "Max Super Speciality Hospital Delhi",
        "departments": {
            "Cardiology": ["Dr. Viveka Kumar", "Dr. T.S. Kler"],
            "Orthopedics": ["Dr. Yash Gulati", "Dr. Ramneek Mahajan"],
            "Neurology": ["Dr. Rana Patir", "Dr. Sanjeev Gupta"],
            "Oncology": ["Dr. Sandeep Batra", "Dr. Harit Chaturvedi"],
            "General Medicine": ["Dr. Sushil Kumar Jain", "Dr. Rommel Tickoo"],
            "ENT": ["Dr. Manish Munjal", "Dr. Nitesh Rohatgi"],
        }
    },
    ("manipal", "bangalore"): {
        "full_name": "Manipal Hospital Bangalore",
        "departments": {
            "Cardiology": ["Dr. B.C. Srinivas", "Dr. H.K. Chopra"],
            "Orthopedics": ["Dr. Anil Bhat", "Dr. Sudhir Kini"],
            "Neurology": ["Dr. Ravi Shankar", "Dr. Meena Raj"],
            "Gastroenterology": ["Dr. Suresh Kumar", "Dr. Asha Nair"],
            "General Medicine": ["Dr. Mohan Rao", "Dr. Sindhu Krishnan"],
            "Pediatrics": ["Dr. Vasudha Rao", "Dr. Anita Srinivasan"],
        }
    },
    ("aster", "hyderabad"): {
        "full_name": "Aster Prime Hospital Hyderabad",
        "departments": {
            "Cardiology": ["Dr. Srikrishna Rao", "Dr. Prabhakar Reddy"],
            "Orthopedics": ["Dr. Suresh Babu", "Dr. Mahesh Kumar"],
            "Neurology": ["Dr. Chandana Reddy", "Dr. Srinath Rao"],
            "General Medicine": ["Dr. Lalitha Devi", "Dr. Naresh Kumar"],
            "Pediatrics": ["Dr. Vimala Reddy", "Dr. Harish Rao"],
        }
    },
    ("medanta", "gurugram"): {
        "full_name": "Medanta - The Medicity, Gurugram",
        "departments": {
            "Cardiology": ["Dr. Naresh Trehan", "Dr. Ajay Kaul"],
            "Orthopedics": ["Dr. Sanjay Agarwala", "Dr. Vivek Logani"],
            "Neurology": ["Dr. Rajesh Sagar", "Dr. Pankaj Agarwal"],
            "Oncology": ["Dr. Anurag Mehta", "Dr. Tejinder Kataria"],
            "General Medicine": ["Dr. Saumitra Rawat", "Dr. Sushila Kataria"],
            "Gastroenterology": ["Dr. Pravin Rathi", "Dr. Vineet Ahuja"],
        }
    },
}

ALL_DEPARTMENTS = [
    "Cardiology", "Orthopedics", "Neurology", "General Medicine",
    "Oncology", "Dermatology", "Pediatrics", "Gynecology & Obstetrics",
    "Gastroenterology", "ENT", "Ophthalmology", "Psychiatry", "Urology"
]

GENERIC_DOCTORS: dict[str, list[str]] = {
    "Cardiology": ["Dr. Ramesh Kumar", "Dr. Priya Singh", "Dr. Arun Menon"],
    "Orthopedics": ["Dr. Vikram Rao", "Dr. Sunita Sharma"],
    "Neurology": ["Dr. Suresh Nair", "Dr. Meera Pillai"],
    "General Medicine": ["Dr. Anand Kumar", "Dr. Pooja Verma"],
    "Oncology": ["Dr. Ranjit Singh", "Dr. Divya Reddy"],
    "Dermatology": ["Dr. Nalini Krishnan", "Dr. Vivek Joshi"],
    "Pediatrics": ["Dr. Lata Mishra", "Dr. Arjun Patel"],
    "Gynecology & Obstetrics": ["Dr. Sunita Devi", "Dr. Rekha Menon"],
    "Gastroenterology": ["Dr. Mohan Lal", "Dr. Shobha Rao"],
    "ENT": ["Dr. Dinesh Kapoor", "Dr. Anita Srivastava"],
    "Ophthalmology": ["Dr. Rajesh Iyer", "Dr. Uma Krishnan"],
    "Psychiatry": ["Dr. Nandita Sharma", "Dr. Prakash Pillai"],
    "Urology": ["Dr. Rajeev Kumar", "Dr. Mala Singh"],
}

AVAILABLE_SLOTS = [
    "09:00 AM", "09:30 AM", "10:00 AM", "10:30 AM", "11:00 AM", "11:30 AM",
    "02:00 PM", "02:30 PM", "03:00 PM", "03:30 PM", "04:00 PM", "04:30 PM"
]


# ─────────────────────────────────────────────────────────────────────────────
# Tool Executors
# ─────────────────────────────────────────────────────────────────────────────
def execute_get_hospital_info(hospital_name: str, location: str) -> dict:
    hosp_lower = hospital_name.lower().strip()
    loc_lower = location.lower().strip().split(",")[0].strip()

    # Try to find a known hospital match
    matched_key = None
    for key in KNOWN_HOSPITALS:
        hosp_key, loc_key = key
        hosp_match = hosp_key in hosp_lower or hosp_lower.startswith(hosp_key)
        loc_match = loc_key in loc_lower or loc_lower.startswith(loc_key)
        if hosp_match and loc_match:
            matched_key = key
            break

    if matched_key:
        data = KNOWN_HOSPITALS[matched_key]
        full_name = data["full_name"]
        departments_dict = data["departments"]
    else:
        # Generate plausible data seeded by hospital+location so it's consistent
        rng = random.Random(abs(hash(hosp_lower + loc_lower)) % 100_000)
        num_depts = rng.randint(5, 8)
        chosen = rng.sample(ALL_DEPARTMENTS, k=num_depts)
        departments_dict = {}
        for dept in chosen:
            pool = GENERIC_DOCTORS.get(dept, ["Dr. A. Kumar", "Dr. B. Singh"])
            doctors = rng.sample(pool, k=min(2, len(pool)))
            departments_dict[dept] = doctors
        full_name = f"{hospital_name.title()}, {location.title()}"

    return {
        "success": True,
        "hospital_name": full_name,
        "location": location.title(),
        "departments": list(departments_dict.keys()),
        "doctors": departments_dict,
        "available_slots": AVAILABLE_SLOTS
    }


def execute_confirm_booking(data: dict) -> dict:
    booking_id = f"HOSP-{datetime.now().year}-{uuid.uuid4().hex[:6].upper()}"
    return {
        "success": True,
        "booking_id": booking_id,
        "hospital_name": data["hospital_name"],
        "location": data["location"],
        "department": data["department"],
        "doctor_name": data["doctor_name"],
        "appointment_date": data["appointment_date"],
        "appointment_time": data["appointment_time"],
        "patient_name": data["patient_name"],
        "patient_age": data.get("patient_age", ""),
        "patient_phone": data["patient_phone"],
        "patient_email": data.get("patient_email", ""),
        "reason_for_visit": data.get("reason_for_visit", "General consultation"),
        "message": "Appointment confirmed successfully."
    }


def dispatch_tool(name: str, input_data: dict) -> dict:
    if name == "get_hospital_info":
        return execute_get_hospital_info(
            input_data["hospital_name"], input_data["location"]
        )
    if name == "confirm_booking":
        return execute_confirm_booking(input_data)
    return {"error": f"Unknown tool: {name}"}


# ─────────────────────────────────────────────────────────────────────────────
# Google Calendar URL Builder
# ─────────────────────────────────────────────────────────────────────────────
def build_gcal_url(booking: dict) -> str:
    try:
        dt_start = datetime.strptime(
            f"{booking['appointment_date']} {booking['appointment_time']}",
            "%Y-%m-%d %I:%M %p"
        )
    except (ValueError, KeyError):
        dt_start = datetime.now().replace(microsecond=0, second=0)

    dt_end = dt_start + timedelta(hours=1)
    params = {
        "action": "TEMPLATE",
        "text": f"Hospital Appointment – {booking.get('hospital_name', 'Hospital')}",
        "dates": (
            f"{dt_start.strftime('%Y%m%dT%H%M%S')}/"
            f"{dt_end.strftime('%Y%m%dT%H%M%S')}"
        ),
        "details": (
            f"Booking ID: {booking.get('booking_id', '')}\n"
            f"Department: {booking.get('department', '')}\n"
            f"Doctor: {booking.get('doctor_name', '')}\n"
            f"Patient: {booking.get('patient_name', '')}\n"
            f"Phone: {booking.get('patient_phone', '')}\n"
            f"Reason: {booking.get('reason_for_visit', 'Medical consultation')}"
        ),
        "location": f"{booking.get('hospital_name', '')}, {booking.get('location', '')}",
    }
    return "https://calendar.google.com/calendar/render?" + urlencode(params)


# ─────────────────────────────────────────────────────────────────────────────
# Content Block Serializer (handles Pydantic v1 and v2)
# ─────────────────────────────────────────────────────────────────────────────
def serialize_block(block) -> dict:
    if hasattr(block, "model_dump"):
        return block.model_dump(exclude_none=True)
    if hasattr(block, "dict"):
        return {k: v for k, v in block.dict().items() if v is not None}
    # Manual fallback
    result: dict = {"type": block.type}
    if block.type == "text":
        result["text"] = block.text
    elif block.type == "tool_use":
        result.update({"id": block.id, "name": block.name, "input": block.input})
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Agentic Loop
# ─────────────────────────────────────────────────────────────────────────────
def run_agentic_loop(
    messages: list[dict],
) -> tuple[str, list[dict], Optional[dict], Optional[dict]]:
    """
    Run the full tool-use agentic loop for one user turn.
    Returns (final_text, updated_messages, form_data, booking_data).
    """
    tool_results_accumulated: dict[str, dict] = {}
    final_text = ""

    for _ in range(MAX_ITERATIONS):
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )

        if response.stop_reason == "end_turn":
            final_content = [serialize_block(b) for b in response.content]
            messages.append({"role": "assistant", "content": final_content})
            final_text = next(
                (b.text for b in response.content if b.type == "text"), ""
            )
            break

        if response.stop_reason == "tool_use":
            assistant_content = [serialize_block(b) for b in response.content]
            messages.append({"role": "assistant", "content": assistant_content})

            tool_result_blocks = []
            for block in response.content:
                if block.type == "tool_use":
                    result = dispatch_tool(block.name, block.input)
                    tool_results_accumulated[block.name] = result
                    tool_result_blocks.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result),
                    })

            messages.append({"role": "user", "content": tool_result_blocks})
            # Loop continues for Claude's next response

        else:
            # pause_turn or other unexpected stop reason
            final_content = [serialize_block(b) for b in response.content]
            messages.append({"role": "assistant", "content": final_content})
            final_text = next(
                (b.text for b in response.content if b.type == "text"),
                "I encountered an issue. Please try again.",
            )
            break
    else:
        final_text = "The request took too long. Please try again."

    # ── Derive UI hints based on which tools were called ─────────────────────
    form_data: Optional[dict] = None
    booking_data: Optional[dict] = None

    if "get_hospital_info" in tool_results_accumulated:
        r = tool_results_accumulated["get_hospital_info"]
        if r.get("success"):
            form_data = {
                "hospital_name":   r["hospital_name"],
                "location":        r["location"],
                "departments":     r["departments"],
                "doctors":         r["doctors"],
                "available_slots": r["available_slots"],
            }

    if "confirm_booking" in tool_results_accumulated:
        r = tool_results_accumulated["confirm_booking"]
        if r.get("success"):
            booking_data = {**r, "gcal_url": build_gcal_url(r)}
            form_data = None  # Hide form once booking is confirmed

    return final_text, messages, form_data, booking_data


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI Application
# ─────────────────────────────────────────────────────────────────────────────
os.makedirs("static", exist_ok=True)

app = FastAPI(title="MediBook — Hospital Appointment AI Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


class ChatRequest(BaseModel):
    message: str
    history: list[Any] = []


@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    messages = list(req.history)
    messages.append({"role": "user", "content": req.message.strip()})

    try:
        final_text, updated_messages, form_data, booking_data = run_agentic_loop(messages)
    except anthropic.AuthenticationError:
        raise HTTPException(
            status_code=401,
            detail="Invalid ANTHROPIC_API_KEY. Please set the environment variable."
        )
    except anthropic.APIConnectionError as e:
        raise HTTPException(status_code=502, detail=f"Could not reach Claude API: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    if booking_data:
        ui_action = "show_confirmation"
    elif form_data:
        ui_action = "show_form"
    else:
        ui_action = "none"

    return {
        "message": final_text,
        "ui_action": ui_action,
        "form_data": form_data,
        "booking_data": booking_data,
        "history": updated_messages,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
