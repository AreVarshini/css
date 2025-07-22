from pydantic import BaseModel

class RoomData(BaseModel):
    temperature: float
    humidity: float
    appliance_usage: float
