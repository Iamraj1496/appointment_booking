import os
import asyncio
import base64
import json
import uuid
import warnings
import pyaudio
import pytz
import random
import hashlib
import datetime
import time
import inspect
import difflib
from typing import Any, Dict, List, Optional, Tuple
import requests
from dotenv import load_dotenv
from aws_sdk_bedrock_runtime.client import BedrockRuntimeClient, InvokeModelWithBidirectionalStreamOperationInput
from aws_sdk_bedrock_runtime.models import InvokeModelWithBidirectionalStreamInputChunk, BidirectionalInputPayloadPart
from aws_sdk_bedrock_runtime.config import Config, HTTPAuthSchemeResolver, SigV4AuthScheme
from smithy_aws_core.credentials_resolvers.environment import EnvironmentCredentialsResolver

# Suppress warnings
warnings.filterwarnings("ignore")

# Audio configuration
INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
CHANNELS = 1
FORMAT = pyaudio.paInt16
CHUNK_SIZE = 1024  # Number of frames per buffer

# Debug mode flag
DEBUG = False

def debug_print(message):
    """Print only if debug mode is enabled"""
    if DEBUG:
        functionName = inspect.stack()[1].function
        if  functionName == 'time_it' or functionName == 'time_it_async':
            functionName = inspect.stack()[2].function
        print('{:%Y-%m-%d %H:%M:%S.%f}'.format(datetime.datetime.now())[:-3] + ' ' + functionName + ' ' + message)

def time_it(label, methodToRun):
    start_time = time.perf_counter()
    result = methodToRun()
    end_time = time.perf_counter()
    debug_print(f"Execution time for {label}: {end_time - start_time:.4f} seconds")
    return result

async def time_it_async(label, methodToRun):
    start_time = time.perf_counter()
    result = await methodToRun()
    end_time = time.perf_counter()
    debug_print(f"Execution time for {label}: {end_time - start_time:.4f} seconds")
    return result

class ToolProcessor:
    def __init__(self, api_client=None):
        # ThreadPoolExecutor could be used for complex implementations
        self.tasks = {}
        self.api = api_client or CalendarAPIClient()
        self.profile: Optional[Dict[str, Any]] = None
        self.selected_calendar: Optional[Dict[str, Any]] = None
        self.contacts_cache: List[Dict[str, Any]] = []
    
    async def process_tool_async(self, tool_name, tool_content):
        """Process a tool call asynchronously and return the result"""
        # Create a unique task ID
        task_id = str(uuid.uuid4())
        
        # Create and store the task
        task = asyncio.create_task(self._run_tool(tool_name, tool_content))
        self.tasks[task_id] = task
        
        try:
            # Wait for the task to complete
            result = await task
            return result
        finally:
            # Clean up the task reference
            if task_id in self.tasks:
                del self.tasks[task_id]
    
    async def _run_tool(self, tool_name, tool_content):
        """Internal method to execute the tool logic"""
        debug_print(f"Processing tool: {tool_name}")
        tool = tool_name.lower()
        
        if False:
            pass
        elif tool == "getprofiledetail":
            self.profile = self.api.get_profile_detail()
            calendars = (self.profile or {}).get("data", {}).get("userCalendars", [])
            applications = (self.profile or {}).get("data", {}).get("userApplications", [])
            return {"status": "ok" if self.profile else "error", "calendars": calendars, "applications": applications}
        elif tool == "getcalendardetail":
            resp = self.api.get_calendar_detail()
            return resp
        elif tool == "selectcalendar":
            content = tool_content.get("content", {})
            data = json.loads(content) if isinstance(content, str) else content
            name = (data.get("calendarName") or data.get("platform") or "").upper()
            details = self.api.get_calendar_detail()
            chosen = None
            for item in details.get("data", []):
                if item.get("calendarName", "").upper() == name:
                    chosen = {"calendarName": item.get("calendarName"), "userCalendarID": item.get("userCalendarID"), "meetingTypes": item.get("meetingTypes", [])}
                    break
            self.selected_calendar = chosen
            return {"selected": chosen}
        elif tool == "allcontacts":
            resp = self.api.get_all_contacts()
            self.contacts_cache = resp.get("contacts", []) if isinstance(resp, dict) else resp.get("data", {}).get("contacts", [])
            return resp
        elif tool == "fuzzyfindcontacts":
            content = tool_content.get("content", {})
            data = json.loads(content) if isinstance(content, str) else content
            names = data.get("names", [])
            top_k = int(data.get("topK", 3))
            if not self.contacts_cache:
                resp = self.api.get_all_contacts()
                self.contacts_cache = resp.get("contacts", []) if isinstance(resp, dict) else resp.get("data", {}).get("contacts", [])
            results = {}
            for name in names:
                scored = []
                for c in self.contacts_cache:
                    display = c.get("displayName") or c.get("name") or ""
                    ratio = difflib.SequenceMatcher(None, name.lower(), display.lower()).ratio()
                    scored.append((ratio, c))
                scored.sort(key=lambda x: x[0], reverse=True)
                results[name] = [s[1] for s in scored[:top_k]]
            return {"matches": results}
        elif tool == "instantscheduling":
            content = tool_content.get("content", {})
            payload = json.loads(content) if isinstance(content, str) else content
            if self.selected_calendar and not payload.get("userCalendarID"):
                payload["userCalendarID"] = self.selected_calendar.get("userCalendarID")
            return self.api.instant_scheduling(payload)
        elif tool == "allevents":
            content = tool_content.get("content", {})
            data = json.loads(content) if isinstance(content, str) else content
            date = data.get("date")
            range_arg = data.get("range", "day")
            return self.api.all_events(date=date, range_value=range_arg)
        elif tool == "getallmissedevents":
            return self.api.get_all_missed_events()
        elif tool == "searchmeeting":
            content = tool_content.get("content", {})
            data = json.loads(content) if isinstance(content, str) else content
            return self.api.search_meeting(data.get("searchText", ""))
        elif tool == "cancelmeeting":
            content = tool_content.get("content", {})
            data = json.loads(content) if isinstance(content, str) else content
            return self.api.cancel_meeting(data.get("eventId", ""), data.get("reason", ""))
        elif tool == "reschedulemeeting":
            content = tool_content.get("content", {})
            data = json.loads(content) if isinstance(content, str) else content
            return self.api.reschedule_meeting(data)
        elif tool == "listcancel":
            return self.api.list_cancelled()
        elif tool == "eventdetails":
            content = tool_content.get("content", {})
            data = json.loads(content) if isinstance(content, str) else content
            return self.api.event_details(data.get("eventId", ""))
        elif tool == "bookingslots":
            content = tool_content.get("content", {})
            data = json.loads(content) if isinstance(content, str) else content
            return self.api.booking_slots(data)
        elif tool == "schedulewithconflictcheck":
            content = tool_content.get("content", {})
            data = json.loads(content) if isinstance(content, str) else content
            meeting_id = data.get("meetingid") or data.get("meetingId")
            return self.api.schedule_with_conflict_check(str(meeting_id))
        elif tool == "multiapi":
            content = tool_content.get("content", {})
            data = json.loads(content) if isinstance(content, str) else content
            mode = (data.get("mode") or "sequential").lower()
            calls = data.get("calls", [])
            async def run_call(spec):
                return await self._run_tool(spec.get("tool", ""), {"content": json.dumps(spec.get("content", {}))})
            if mode == "auto":
                results = await asyncio.gather(*[run_call(c) for c in calls], return_exceptions=False)
            else:
                results = []
                for c in calls:
                    results.append(await run_call(c))
            return {"results": results}
        else:
            return {
                "error": f"Unsupported tool: {tool_name}"
            }

class CalendarAPIClient:
    def __init__(self, base_url: str = "https://dev-conclaves-cms-be.cdians.com:8000"):
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()

    def _get(self, path: str, params=None):
        url = f"{self.base_url}{path}"
        r = self.session.get(url, params=params, timeout=30)
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, json_body):
        url = f"{self.base_url}{path}"
        r = self.session.post(url, json=json_body, timeout=30)
        r.raise_for_status()
        return r.json()

    def _put(self, path: str, json_body):
        url = f"{self.base_url}{path}"
        r = self.session.put(url, json=json_body, timeout=30)
        r.raise_for_status()
        return r.json()

    def get_profile_detail(self):
        return self._get("/api/users/getprofiledetail")

    def get_calendar_detail(self):
        return self._get("/api/users/getcalendardetail")

    def instant_scheduling(self, payload):
        return self._post("/api/users/instantscheduling", payload)

    def all_events(self, date, range_value="day"):
        return self._get("/calendar/allevents", params={"date": date, "range": range_value})

    def get_all_missed_events(self):
        return self._get("/calendar/getallmissedevents")

    def get_all_contacts(self):
        return self._get("/calendar/allcontacts")

    def cancel_meeting(self, event_id, reason):
        return self._put("/calendar/cancelmeeting", {"eventId": event_id, "reason": reason})

    def reschedule_meeting(self, body):
        return self._put("/calendar/reschedulemeeting", body)

    def search_meeting(self, search_text):
        return self._post("/calendar/searchmeeting", {"searchText": search_text})

    def list_cancelled(self):
        return self._get("/calendar/listcancel")

    def event_details(self, event_id):
        return self._post("/calendar/eventdetails", {"eventId": event_id})

    def booking_slots(self, payload):
        return self._post("/book/bookingslots?range=10", payload)

    def schedule_with_conflict_check(self, meeting_id):
        path = f"/book/schedule-meeting-with-conflict-check/{meeting_id}"
        return self._post(path, {"meetingid": meeting_id})

class BedrockStreamManager:
    """Manages bidirectional streaming with AWS Bedrock using asyncio"""
    
    # Event templates
    START_SESSION_EVENT = '''{
        "event": {
            "sessionStart": {
            "inferenceConfiguration": {
                "maxTokens": 1024,
                "topP": 0.9,
                "temperature": 0.7
                }
            }
        }
    }'''

    CONTENT_START_EVENT = '''{
        "event": {
            "contentStart": {
            "promptName": "%s",
            "contentName": "%s",
            "type": "AUDIO",
            "interactive": true,
            "role": "USER",
            "audioInputConfiguration": {
                "mediaType": "audio/lpcm",
                "sampleRateHertz": 16000,
                "sampleSizeBits": 16,
                "channelCount": 1,
                "audioType": "SPEECH",
                "encoding": "base64"
                }
            }
        }
    }'''

    AUDIO_EVENT_TEMPLATE = '''{
        "event": {
            "audioInput": {
            "promptName": "%s",
            "contentName": "%s",
            "content": "%s"
            }
        }
    }'''

    TEXT_CONTENT_START_EVENT = '''{
        "event": {
            "contentStart": {
            "promptName": "%s",
            "contentName": "%s",
            "type": "TEXT",
            "role": "%s",
            "interactive": false,
                "textInputConfiguration": {
                    "mediaType": "text/plain"
                }
            }
        }
    }'''

    TEXT_INPUT_EVENT = '''{
        "event": {
            "textInput": {
            "promptName": "%s",
            "contentName": "%s",
            "content": "%s"
            }
        }
    }'''

    TOOL_CONTENT_START_EVENT = '''{
        "event": {
            "contentStart": {
                "promptName": "%s",
                "contentName": "%s",
                "interactive": false,
                "type": "TOOL",
                "role": "TOOL",
                "toolResultInputConfiguration": {
                    "toolUseId": "%s",
                    "type": "TEXT",
                    "textInputConfiguration": {
                        "mediaType": "text/plain"
                    }
                }
            }
        }
    }'''

    CONTENT_END_EVENT = '''{
        "event": {
            "contentEnd": {
            "promptName": "%s",
            "contentName": "%s"
            }
        }
    }'''

    PROMPT_END_EVENT = '''{
        "event": {
            "promptEnd": {
            "promptName": "%s"
            }
        }
    }'''

    SESSION_END_EVENT = '''{
        "event": {
            "sessionEnd": {}
        }
    }'''
    
    def start_prompt(self):
        """Create a promptStart event"""
        get_default_tool_schema = json.dumps({
            "type": "object",
            "properties": {},
            "required": []
        })

        get_order_tracking_schema = json.dumps({
            "type": "object",
            "properties": {
                "orderId": {
                    "type": "string",
                    "description": "The order number or ID to track"
                },
                "requestNotifications": {
                    "type": "boolean",
                    "description": "Whether to set up notifications for this order",
                    "default": False
                }
            },
            "required": ["orderId"]
        })

        
        prompt_start_event = {
            "event": {
                "promptStart": {
                    "promptName": self.prompt_name,
                    "textOutputConfiguration": {
                        "mediaType": "text/plain"
                    },
                    "audioOutputConfiguration": {
                        "mediaType": "audio/lpcm",
                        "sampleRateHertz": 24000,
                        "sampleSizeBits": 16,
                        "channelCount": 1,
                        "voiceId": "matthew",
                        "encoding": "base64",
                        "audioType": "SPEECH"
                    },
                    "toolUseOutputConfiguration": {
                        "mediaType": "application/json"
                    },
                    "toolConfiguration": {
                        "tools": [
                            
                            {"toolSpec": {"name": "getProfileDetail", "description": "Fetch user profile and calendars for initialization.", "inputSchema": {"json": get_default_tool_schema}}},
                            {"toolSpec": {"name": "getCalendarDetail", "description": "Fetch calendar-specific details and meeting types.", "inputSchema": {"json": get_default_tool_schema}}},
                            {"toolSpec": {"name": "selectCalendar", "description": "Select GOOGLE or OUTLOOK calendar.", "inputSchema": {"json": json.dumps({"type":"object","properties":{"calendarName":{"type":"string"}},"required":["calendarName"]})}}},
                            {"toolSpec": {"name": "allContacts", "description": "Retrieve contact list for name matching.", "inputSchema": {"json": get_default_tool_schema}}},
                            {"toolSpec": {"name": "fuzzyFindContacts", "description": "Fuzzy-match spoken names to contacts.", "inputSchema": {"json": json.dumps({"type":"object","properties":{"names":{"type":"array"},"topK":{"type":"number"}},"required":["names"]})}}},
                            {"toolSpec": {"name": "instantScheduling", "description": "Schedule instant meeting using selected calendar.", "inputSchema": {"json": json.dumps({"type":"object","properties":{"meetingName":{"type":"string"},"meetingType":{"type":"string"},"duration":{"type":"object"},"colorCode":{"type":"string"},"userCalendarID":{"type":"number"},"date":{"type":"string"},"time":{"type":"string"},"attendees":{"type":"array"},"optionalAttendees":{"type":"array"},"isOnlineMeeting":{"type":"boolean"},"isMoMEnabled":{"type":"boolean"},"description":{"type":"string"},"countryCode":{"type":"string"},"phoneNumber":{"type":"string"},"locationId":{"type":"number"}},"required":["meetingName","meetingType","duration","date","time","attendees"]})}}},
                            {"toolSpec": {"name": "allEvents", "description": "List events by date and range.", "inputSchema": {"json": json.dumps({"type":"object","properties":{"date":{"type":"string"},"range":{"type":"string"}},"required":["date"]})}}},
                            {"toolSpec": {"name": "getAllMissedEvents", "description": "List missed events.", "inputSchema": {"json": get_default_tool_schema}}},
                            {"toolSpec": {"name": "searchMeeting", "description": "Search meetings by text.", "inputSchema": {"json": json.dumps({"type":"object","properties":{"searchText":{"type":"string"}},"required":["searchText"]})}}},
                            {"toolSpec": {"name": "cancelMeeting", "description": "Cancel a meeting by eventId.", "inputSchema": {"json": json.dumps({"type":"object","properties":{"eventId":{"type":"string"},"reason":{"type":"string"}},"required":["eventId","reason"]})}}},
                            {"toolSpec": {"name": "rescheduleMeeting", "description": "Reschedule a meeting.", "inputSchema": {"json": get_default_tool_schema}}},
                            {"toolSpec": {"name": "listCancel", "description": "List cancelled meetings.", "inputSchema": {"json": get_default_tool_schema}}},
                            {"toolSpec": {"name": "eventDetails", "description": "Get details for eventId.", "inputSchema": {"json": json.dumps({"type":"object","properties":{"eventId":{"type":"string"}},"required":["eventId"]})}}},
                            {"toolSpec": {"name": "bookingSlots", "description": "Get available booking slots.", "inputSchema": {"json": json.dumps({"type":"object","properties":{"date":{"type":"string"},"duration":{"type":"number"},"units":{"type":"string"},"userId":{"type":"number"},"meetingTypeId":{"type":"number"},"userTimeZone":{"type":"string"},"scheduleId":{"type":"number"}},"required":["date","duration","units","userId","meetingTypeId","userTimeZone","scheduleId"]})}}},
                            {"toolSpec": {"name": "scheduleWithConflictCheck", "description": "Schedule with conflict detection.", "inputSchema": {"json": json.dumps({"type":"object","properties":{"meetingid":{"type":"string"}},"required":["meetingid"]})}}},
                            {"toolSpec": {"name": "multiApi", "description": "Run multiple API calls; mode=auto for parallel.", "inputSchema": {"json": json.dumps({"type":"object","properties":{"mode":{"type":"string"},"calls":{"type":"array"}},"required":["calls"]})}}}
                        ]
                    }
                }
            }
        }
        
        return json.dumps(prompt_start_event)
    
    def tool_result_event(self, content_name, content, role):
        """Create a tool result event"""

        if isinstance(content, dict):
            content_json_string = json.dumps(content)
        else:
            content_json_string = content
            
        tool_result_event = {
            "event": {
                "toolResult": {
                    "promptName": self.prompt_name,
                    "contentName": content_name,
                    "content": content_json_string
                }
            }
        }
        return json.dumps(tool_result_event)
   
    def __init__(self, model_id='amazon.nova-sonic-v1:0', region='us-east-1'):
        """Initialize the stream manager."""
        self.model_id = model_id
        self.region = region
        
        # Replace RxPy subjects with asyncio queues
        self.audio_input_queue = asyncio.Queue()
        self.audio_output_queue = asyncio.Queue()
        self.output_queue = asyncio.Queue()
        
        self.response_task = None
        self.stream_response = None
        self.is_active = False
        self.barge_in = False
        self.bedrock_client = None
        
        # Audio playback components
        self.audio_player = None
        
        # Text response components
        self.display_assistant_text = False
        self.role = None

        # Session information
        self.prompt_name = str(uuid.uuid4())
        self.content_name = str(uuid.uuid4())
        self.audio_content_name = str(uuid.uuid4())
        self.toolUseContent = ""
        self.toolUseId = ""
        self.toolName = ""

        # Add a tool processor
        self.tool_processor = ToolProcessor(api_client=CalendarAPIClient())
        
        # Add tracking for in-progress tool calls
        self.pending_tool_tasks = {}

    def _initialize_client(self):
        """Initialize the Bedrock client."""
        config = Config(
            endpoint_uri=f"https://bedrock-runtime.{self.region}.amazonaws.com",
            region=self.region,
            aws_credentials_identity_resolver=EnvironmentCredentialsResolver(),
            http_auth_scheme_resolver=HTTPAuthSchemeResolver(),
            http_auth_schemes={"aws.auth#sigv4": SigV4AuthScheme()}
        )
        self.bedrock_client = BedrockRuntimeClient(config=config)
    
    async def initialize_stream(self):
        """Initialize the bidirectional stream with Bedrock."""
        if not self.bedrock_client:
            self._initialize_client()
        
        try:
            self.stream_response = await time_it_async("invoke_model_with_bidirectional_stream", lambda : self.bedrock_client.invoke_model_with_bidirectional_stream( InvokeModelWithBidirectionalStreamOperationInput(model_id=self.model_id)))
            self.is_active = True
            default_system_prompt = (
                "You are a voice-first calendar assistant. Policy: "
                "1) On initialization, ALWAYS call getProfileDetail; then ask user to choose MS Teams or Google Calendar per userCalendars. "
                "2) After selection, store userCalendarID; call getCalendarDetail when meetingTypes needed. "
                "3) For booking, call allContacts then fuzzyFindContacts for attendee names; confirm top matches; then instantScheduling. "
                "4) For checking meetings, use allEvents (date, range=day returns +4 days) or searchMeeting; use eventDetails if asked. "
                "5) For reschedule/cancel, confirm the target event and use rescheduleMeeting/cancelMeeting. "
                "6) For availability, use bookingSlots with meetingTypeId, scheduleId (from profile.get defaultSchedule) and userTimeZone. Optionally scheduleWithConflictCheck. "
                "7) If user/tool parameter indicates parallelism, use multiApi with mode=auto to run calls concurrently. "
                "8) Maintain context; handle mispronunciations with top-3 fuzzy matches; be concise and natural."
            )
            
            # Send initialization events
            prompt_event = self.start_prompt()
            text_content_start = self.TEXT_CONTENT_START_EVENT % (self.prompt_name, self.content_name, "SYSTEM")
            text_content = self.TEXT_INPUT_EVENT % (self.prompt_name, self.content_name, default_system_prompt)
            text_content_end = self.CONTENT_END_EVENT % (self.prompt_name, self.content_name)
            
            init_events = [self.START_SESSION_EVENT, prompt_event, text_content_start, text_content, text_content_end]
            
            for event in init_events:
                await self.send_raw_event(event)
                # Small delay between init events
                await asyncio.sleep(0.1)
            
            # Start listening for responses
            self.response_task = asyncio.create_task(self._process_responses())
            
            # Start processing audio input
            asyncio.create_task(self._process_audio_input())
            
            # Wait a bit to ensure everything is set up
            await asyncio.sleep(0.1)
            
            debug_print("Stream initialized successfully")
            return self
        except Exception as e:
            self.is_active = False
            print(f"Failed to initialize stream: {str(e)}")
            raise
    
    async def send_raw_event(self, event_json):
        """Send a raw event JSON to the Bedrock stream."""
        if not self.stream_response or not self.is_active:
            debug_print("Stream not initialized or closed")
            return
       
        event = InvokeModelWithBidirectionalStreamInputChunk(
            value=BidirectionalInputPayloadPart(bytes_=event_json.encode('utf-8'))
        )
        
        try:
            await self.stream_response.input_stream.send(event)
            # For debugging large events, you might want to log just the type
            if DEBUG:
                if len(event_json) > 200:
                    event_type = json.loads(event_json).get("event", {}).keys()
                    debug_print(f"Sent event type: {list(event_type)}")
                else:
                    debug_print(f"Sent event: {event_json}")
        except Exception as e:
            debug_print(f"Error sending event: {str(e)}")
            if DEBUG:
                import traceback
                traceback.print_exc()
    
    async def send_audio_content_start_event(self):
        """Send a content start event to the Bedrock stream."""
        content_start_event = self.CONTENT_START_EVENT % (self.prompt_name, self.audio_content_name)
        await self.send_raw_event(content_start_event)
    
    async def _process_audio_input(self):
        """Process audio input from the queue and send to Bedrock."""
        while self.is_active:
            try:
                # Get audio data from the queue
                data = await self.audio_input_queue.get()
                
                audio_bytes = data.get('audio_bytes')
                if not audio_bytes:
                    debug_print("No audio bytes received")
                    continue
                
                # Base64 encode the audio data
                blob = base64.b64encode(audio_bytes)
                audio_event = self.AUDIO_EVENT_TEMPLATE % (
                    self.prompt_name, 
                    self.audio_content_name, 
                    blob.decode('utf-8')
                )
                
                # Send the event
                await self.send_raw_event(audio_event)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                debug_print(f"Error processing audio: {e}")
                if DEBUG:
                    import traceback
                    traceback.print_exc()
    
    def add_audio_chunk(self, audio_bytes):
        """Add an audio chunk to the queue."""
        self.audio_input_queue.put_nowait({
            'audio_bytes': audio_bytes,
            'prompt_name': self.prompt_name,
            'content_name': self.audio_content_name
        })
    
    async def send_audio_content_end_event(self):
        """Send a content end event to the Bedrock stream."""
        if not self.is_active:
            debug_print("Stream is not active")
            return
        
        content_end_event = self.CONTENT_END_EVENT % (self.prompt_name, self.audio_content_name)
        await self.send_raw_event(content_end_event)
        debug_print("Audio ended")
    
    async def send_tool_start_event(self, content_name, tool_use_id):
        """Send a tool content start event to the Bedrock stream."""
        content_start_event = self.TOOL_CONTENT_START_EVENT % (self.prompt_name, content_name, tool_use_id)
        debug_print(f"Sending tool start event: {content_start_event}")  
        await self.send_raw_event(content_start_event)

    async def send_tool_result_event(self, content_name, tool_result):
        """Send a tool content event to the Bedrock stream."""
        # Use the actual tool result from processToolUse
        tool_result_event = self.tool_result_event(content_name=content_name, content=tool_result, role="TOOL")
        debug_print(f"Sending tool result event: {tool_result_event}")
        await self.send_raw_event(tool_result_event)
    
    async def send_tool_content_end_event(self, content_name):
        """Send a tool content end event to the Bedrock stream."""
        tool_content_end_event = self.CONTENT_END_EVENT % (self.prompt_name, content_name)
        debug_print(f"Sending tool content event: {tool_content_end_event}")
        await self.send_raw_event(tool_content_end_event)
    
    async def send_prompt_end_event(self):
        """Close the stream and clean up resources."""
        if not self.is_active:
            debug_print("Stream is not active")
            return
        
        prompt_end_event = self.PROMPT_END_EVENT % (self.prompt_name)
        await self.send_raw_event(prompt_end_event)
        debug_print("Prompt ended")
        
    async def send_session_end_event(self):
        """Send a session end event to the Bedrock stream."""
        if not self.is_active:
            debug_print("Stream is not active")
            return

        await self.send_raw_event(self.SESSION_END_EVENT)
        self.is_active = False
        debug_print("Session ended")
    
    async def _process_responses(self):
        """Process incoming responses from Bedrock."""
        try:            
            while self.is_active:
                try:
                    output = await self.stream_response.await_output()
                    result = await output[1].receive()
                    if result.value and result.value.bytes_:
                        try:
                            response_data = result.value.bytes_.decode('utf-8')
                            json_data = json.loads(response_data)
                            
                            # Handle different response types
                            if 'event' in json_data:
                                if 'completionStart' in json_data['event']:
                                    debug_print(f"completionStart: {json_data['event']}")
                                elif 'contentStart' in json_data['event']:
                                    debug_print("Content start detected")
                                    content_start = json_data['event']['contentStart']
                                    # set role
                                    self.role = content_start['role']
                                    # Check for speculative content
                                    if 'additionalModelFields' in content_start:
                                        try:
                                            additional_fields = json.loads(content_start['additionalModelFields'])
                                            if additional_fields.get('generationStage') == 'SPECULATIVE':
                                                debug_print("Speculative content detected")
                                                self.display_assistant_text = True
                                            else:
                                                self.display_assistant_text = False
                                        except json.JSONDecodeError:
                                            debug_print("Error parsing additionalModelFields")
                                elif 'textOutput' in json_data['event']:
                                    text_content = json_data['event']['textOutput']['content']
                                    role = json_data['event']['textOutput']['role']
                                    # Check if there is a barge-in
                                    if '{ "interrupted" : true }' in text_content:
                                        debug_print("Barge-in detected. Stopping audio output.")
                                        self.barge_in = True

                                    if (self.role == "ASSISTANT" and self.display_assistant_text):
                                        print(f"Assistant: {text_content}")
                                    elif (self.role == "USER"):
                                        print(f"User: {text_content}")
                                elif 'audioOutput' in json_data['event']:
                                    audio_content = json_data['event']['audioOutput']['content']
                                    audio_bytes = base64.b64decode(audio_content)
                                    await self.audio_output_queue.put(audio_bytes)
                                elif 'toolUse' in json_data['event']:
                                    self.toolUseContent = json_data['event']['toolUse']
                                    self.toolName = json_data['event']['toolUse']['toolName']
                                    self.toolUseId = json_data['event']['toolUse']['toolUseId']
                                    debug_print(f"Tool use detected: {self.toolName}, ID: {self.toolUseId}")
                                elif 'contentEnd' in json_data['event'] and json_data['event'].get('contentEnd', {}).get('type') == 'TOOL':
                                    debug_print("Processing tool use and sending result")
                                     # Start asynchronous tool processing - non-blocking
                                    self.handle_tool_request(self.toolName, self.toolUseContent, self.toolUseId)
                                    debug_print("Processing tool use asynchronously")
                                elif 'contentEnd' in json_data['event']:
                                    debug_print("Content end")
                                elif 'completionEnd' in json_data['event']:
                                    # Handle end of conversation, no more response will be generated
                                    debug_print("End of response sequence")
                                elif 'usageEvent' in json_data['event']:
                                    debug_print(f"UsageEvent: {json_data['event']}")
                            # Put the response in the output queue for other components
                            await self.output_queue.put(json_data)
                        except json.JSONDecodeError:
                            await self.output_queue.put({"raw_data": response_data})
                except StopAsyncIteration:
                    # Stream has ended
                    break
                except Exception as e:
                   # Handle ValidationException properly
                    if "ValidationException" in str(e):
                        error_message = str(e)
                        print(f"Validation error: {error_message}")
                    else:
                        print(f"Error receiving response: {e}")
                    break
                    
        except Exception as e:
            print(f"Response processing error: {e}")
        finally:
            self.is_active = False

    def handle_tool_request(self, tool_name, tool_content, tool_use_id):
        """Handle a tool request asynchronously"""
        # Create a unique content name for this tool response
        tool_content_name = str(uuid.uuid4())
        
        # Create an asynchronous task for the tool execution
        task = asyncio.create_task(self._execute_tool_and_send_result(
            tool_name, tool_content, tool_use_id, tool_content_name))
        
        # Store the task
        self.pending_tool_tasks[tool_content_name] = task
        
        # Add error handling
        task.add_done_callback(
            lambda t: self._handle_tool_task_completion(t, tool_content_name))
    
    def _handle_tool_task_completion(self, task, content_name):
        """Handle the completion of a tool task"""
        # Remove task from pending tasks
        if content_name in self.pending_tool_tasks:
            del self.pending_tool_tasks[content_name]
        
        # Handle any exceptions
        if task.done() and not task.cancelled():
            exception = task.exception()
            if exception:
                debug_print(f"Tool task failed: {str(exception)}")
    
    async def _execute_tool_and_send_result(self, tool_name, tool_content, tool_use_id, content_name):
        """Execute a tool and send the result"""
        try:
            debug_print(f"Starting tool execution: {tool_name}")
            
            # Process the tool - this doesn't block the event loop
            tool_result = await self.tool_processor.process_tool_async(tool_name, tool_content)
            
            # Send the result sequence
            await self.send_tool_start_event(content_name, tool_use_id)
            await self.send_tool_result_event(content_name, tool_result)
            await self.send_tool_content_end_event(content_name)
            
            debug_print(f"Tool execution complete: {tool_name}")
        except Exception as e:
            debug_print(f"Error executing tool {tool_name}: {str(e)}")
            # Try to send an error response if possible
            try:
                error_result = {"error": f"Tool execution failed: {str(e)}"}
                
                await self.send_tool_start_event(content_name, tool_use_id)
                await self.send_tool_result_event(content_name, error_result)
                await self.send_tool_content_end_event(content_name)
            except Exception as send_error:
                debug_print(f"Failed to send error response: {str(send_error)}")
    
    async def close(self):
        """Close the stream properly."""
        if not self.is_active:
            return
        
        # Cancel any pending tool tasks
        for task in self.pending_tool_tasks.values():
            task.cancel()

        if self.response_task and not self.response_task.done():
            self.response_task.cancel()

        await self.send_audio_content_end_event()
        await self.send_prompt_end_event()
        await self.send_session_end_event()

        if self.stream_response:
            await self.stream_response.input_stream.close()

class AudioStreamer:
    """Handles continuous microphone input and audio output using separate streams."""
    
    def __init__(self, stream_manager):
        self.stream_manager = stream_manager
        self.is_streaming = False
        self.loop = asyncio.get_event_loop()

        # Initialize PyAudio
        debug_print("AudioStreamer Initializing PyAudio...")
        self.p = time_it("AudioStreamerInitPyAudio", pyaudio.PyAudio)
        debug_print("AudioStreamer PyAudio initialized")

        # Initialize separate streams for input and output
        # Input stream with callback for microphone
        debug_print("Opening input audio stream...")
        self.input_stream = time_it("AudioStreamerOpenAudio", lambda  : self.p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=INPUT_SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_SIZE,
            stream_callback=self.input_callback
        ))
        debug_print("input audio stream opened")

        # Output stream for direct writing (no callback)
        debug_print("Opening output audio stream...")
        self.output_stream = time_it("AudioStreamerOpenAudio", lambda  : self.p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=OUTPUT_SAMPLE_RATE,
            output=True,
            frames_per_buffer=CHUNK_SIZE
        ))

        debug_print("output audio stream opened")

    def input_callback(self, in_data, frame_count, time_info, status):
        """Callback function that schedules audio processing in the asyncio event loop"""
        if self.is_streaming and in_data:
            # Schedule the task in the event loop
            asyncio.run_coroutine_threadsafe(
                self.process_input_audio(in_data), 
                self.loop
            )
        return (None, pyaudio.paContinue)

    async def process_input_audio(self, audio_data):
        """Process a single audio chunk directly"""
        try:
            # Send audio to Bedrock immediately
            self.stream_manager.add_audio_chunk(audio_data)
        except Exception as e:
            if self.is_streaming:
                print(f"Error processing input audio: {e}")
    
    async def play_output_audio(self):
        """Play audio responses from Nova Sonic"""
        while self.is_streaming:
            try:
                # Check for barge-in flag
                if self.stream_manager.barge_in:
                    # Clear the audio queue
                    while not self.stream_manager.audio_output_queue.empty():
                        try:
                            self.stream_manager.audio_output_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                    self.stream_manager.barge_in = False
                    # Small sleep after clearing
                    await asyncio.sleep(0.05)
                    continue
                
                # Get audio data from the stream manager's queue
                audio_data = await asyncio.wait_for(
                    self.stream_manager.audio_output_queue.get(),
                    timeout=0.1
                )
                
                if audio_data and self.is_streaming:
                    # Write directly to the output stream in smaller chunks
                    chunk_size = CHUNK_SIZE  # Use the same chunk size as the stream
                    
                    # Write the audio data in chunks to avoid blocking too long
                    for i in range(0, len(audio_data), chunk_size):
                        if not self.is_streaming:
                            break
                        
                        end = min(i + chunk_size, len(audio_data))
                        chunk = audio_data[i:end]
                        
                        # Create a new function that captures the chunk by value
                        def write_chunk(data):
                            return self.output_stream.write(data)
                        
                        # Pass the chunk to the function
                        await asyncio.get_event_loop().run_in_executor(None, write_chunk, chunk)
                        
                        # Brief yield to allow other tasks to run
                        await asyncio.sleep(0.001)
                    
            except asyncio.TimeoutError:
                # No data available within timeout, just continue
                continue
            except Exception as e:
                if self.is_streaming:
                    print(f"Error playing output audio: {str(e)}")
                    import traceback
                    traceback.print_exc()
                await asyncio.sleep(0.05)
    
    async def start_streaming(self):
        """Start streaming audio."""
        if self.is_streaming:
            return
        
        print("Starting audio streaming. Speak into your microphone...")
        print("Press Enter to stop streaming...")
        
        # Send audio content start event
        await time_it_async("send_audio_content_start_event", lambda : self.stream_manager.send_audio_content_start_event())
        
        self.is_streaming = True
        
        # Start the input stream if not already started
        if not self.input_stream.is_active():
            self.input_stream.start_stream()
        
        # Start processing tasks
        #self.input_task = asyncio.create_task(self.process_input_audio())
        self.output_task = asyncio.create_task(self.play_output_audio())
        
        # Wait for user to press Enter to stop
        await asyncio.get_event_loop().run_in_executor(None, input)
        
        # Once input() returns, stop streaming
        await self.stop_streaming()
    
    async def stop_streaming(self):
        """Stop streaming audio."""
        if not self.is_streaming:
            return
            
        self.is_streaming = False

        # Cancel the tasks
        tasks = []
        if hasattr(self, 'input_task') and not self.input_task.done():
            tasks.append(self.input_task)
        if hasattr(self, 'output_task') and not self.output_task.done():
            tasks.append(self.output_task)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        # Stop and close the streams
        if self.input_stream:
            if self.input_stream.is_active():
                self.input_stream.stop_stream()
            self.input_stream.close()
        if self.output_stream:
            if self.output_stream.is_active():
                self.output_stream.stop_stream()
            self.output_stream.close()
        if self.p:
            self.p.terminate()
        
        await self.stream_manager.close() 


class AudioWebSocketServer:
    """WebSocket server for real-time bidirectional audio streaming (Frontend <-> Backend)."""
    def __init__(self, host: str = "0.0.0.0", port: int = 8765):
        self.host = host
        self.port = port
        self.server = None

    async def handler(self, websocket):
        from websockets.exceptions import ConnectionClosed
        stream_manager = BedrockStreamManager(model_id='amazon.nova-sonic-v1:0', region='us-east-1')
        await stream_manager.initialize_stream()
        await stream_manager.send_audio_content_start_event()

        async def pump_audio_out():
            try:
                while True:
                    audio_bytes = await stream_manager.audio_output_queue.get()
                    await websocket.send(audio_bytes)
            except Exception:
                return

        pump_task = asyncio.create_task(pump_audio_out())
        try:
            async for message in websocket:
                if isinstance(message, bytes):
                    stream_manager.add_audio_chunk(message)
                else:
                    try:
                        obj = json.loads(message)
                        if obj.get("type") == "end":
                            await stream_manager.send_audio_content_end_event()
                        elif obj.get("type") == "start":
                            await stream_manager.send_audio_content_start_event()
                    except Exception:
                        continue
        except ConnectionClosed:
            pass
        finally:
            pump_task.cancel()
            await stream_manager.close()

    async def start(self):
        import websockets
        self.server = await websockets.serve(self.handler, self.host, self.port, max_size=None, ping_interval=20)
        print(f"Audio WebSocket server listening on ws://{self.host}:{self.port}")
        await self.server.wait_closed()

async def main(debug=False):
    """Main function to run the application."""
    global DEBUG
    DEBUG = debug

    if os.environ.get("RUN_WS", "0") == "1":
        server = AudioWebSocketServer()
        await server.start()
        return

    stream_manager = BedrockStreamManager(model_id='amazon.nova-sonic-v1:0', region='us-east-1')
    audio_streamer = AudioStreamer(stream_manager)
    await time_it_async("initialize_stream", stream_manager.initialize_stream)
    try:
        await audio_streamer.start_streaming()
    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        await audio_streamer.stop_streaming()
        

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Nova Sonic Python Streaming')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    parser.add_argument('--ws', action='store_true', help='Run WebSocket audio server')
    args = parser.parse_args()
    # Load .env early
    load_dotenv()
    # Set your AWS credentials here or use environment variables
    # os.environ['AWS_ACCESS_KEY_ID'] = "AWS_ACCESS_KEY_ID"
    # os.environ['AWS_SECRET_ACCESS_KEY'] = "AWS_SECRET_ACCESS_KEY"
    # os.environ['AWS_DEFAULT_REGION'] = "us-east-1"

    # Run the main function
    try:
        if args.ws:
            os.environ["RUN_WS"] = "1"
        asyncio.run(main(debug=args.debug))
    except Exception as e:
        print(f"Application error: {e}")
        if args.debug:
            import traceback
            traceback.print_exc()
