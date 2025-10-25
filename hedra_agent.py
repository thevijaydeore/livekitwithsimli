from dotenv import load_dotenv
import os
import asyncio
from PIL import Image

from livekit import agents
from livekit.agents import AgentSession, Agent, RoomInputOptions, RoomOutputOptions
from livekit.plugins import (
    openai,
    cartesia,
    deepgram,
    noise_cancellation,
    silero,
    hedra,
)
from livekit.plugins.turn_detector.multilingual import MultilingualModel


load_dotenv()





class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are an iPear customer service AI assistant. "
                "Use the 'ask_knowledge_base' tool for any iPear-related questions. "
                "Keep responses conversational and helpful. "
                "Format numbers and units naturally for speech - say 'five hundred and twelve gigabytes' instead of 'five one two GB', "
                "'one hundred and twenty-eight gigabytes' instead of 'one two eight GB', and 'one terabyte' instead of 'one TB'."
            ),

        )

async def entrypoint(ctx: agents.JobContext):
    session = AgentSession(
        stt=deepgram.STT(model="nova-3", language="multi"),
        llm=openai.LLM(model="gpt-4o-mini"),
        tts=cartesia.TTS(model="sonic-2", voice="f786b574-daa5-4673-aa0c-cbe3e8534c02"),
        vad=silero.VAD.load(),
        turn_detection=MultilingualModel(),
    )

    # Avatar setup
    avatar_image = Image.open(r"C:\Users\iamvi\Downloads\favicon.png")
    avatar = hedra.AvatarSession(avatar_image=avatar_image)
    await avatar.start(session, room=ctx.room)

    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
            close_on_disconnect=False,
        ),
        room_output_options=RoomOutputOptions(
            audio_enabled=False,  # Avatar handles audio
        ),
    )

    await session.generate_reply(
        instructions="Greet the user as an iPear customer service representative. Speak english."
    )

if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))