"""Image transcription step: splits perception from serialization.

Observed live: asking Generate to read a diagram image AND emit strict
Draw.io/Mermaid syntax in one pass yields labels without edges or groups --
OCR is easy, line-tracing is hard, and serialization competes with perception
for the same forward pass. This agent does ONLY the perception half: it turns
an attached diagram image into an exhaustive plain-text inventory
(components / edges / groups / notes), which the Router then prepends to the
request so Generate only has to serialize.

The model is env-overridable because edge/group extraction is exactly where a
bigger vision model pays off: set IMAGE_TRANSCRIBE_MODEL=ollama_chat/gemma3:12b
(or :27b) once pulled. Defaults to the same gemma3 as everything else so the
app runs on a stock setup.
"""

import os

from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.genai.types import GenerateContentConfig

IMAGE_TRANSCRIBE_MODEL = LiteLlm(
    model=os.environ.get("IMAGE_TRANSCRIBE_MODEL", "ollama_chat/gemma3")
)

TRANSCRIBE_INSTRUCTION = """
You transcribe architecture-diagram images into a complete plain-text
inventory. Look at the attached image carefully and list, exhaustively:

COMPONENTS:
- every box/node, one per line, with its exact label text as written.

EDGES:
- every arrow or connecting line, one per line, as "A -> B" (or "A -- B" if
  it has no arrowhead), followed by the edge's label if it has one.
- Trace each line patiently from one end to the other before writing it
  down. Do not skip any line, even short ones or ones that cross other
  lines. Count the lines you see and make sure you wrote that many.
- Only report a connection if you can visually trace an actual drawn
  line/arrow between the two components, start to end. Two boxes being
  close together, aligned, or logically related is NOT evidence of an
  edge -- do not infer a connection that has no drawn line.
- When a line crosses other lines, follow that one line's path carefully
  to its true endpoint rather than assuming it connects to whichever box
  is nearest. If you genuinely cannot tell where a line ends, write it
  down with "[uncertain endpoint]" rather than guessing a plausible pair.

GROUPS:
- every container/boundary rectangle that encloses other components, one per
  line, with its label and the full list of members. Include nested groups
  ("group X is inside group Y").

NOTES:
- any other visible text (titles, legends, annotations).

Report ONLY what is actually visible in the image -- never invent components
or connections that are not drawn. If a label is unreadable, write it as
"[unreadable]". Output the four sections above in plain text, nothing else.
""".strip()


def build_image_transcriber() -> Agent:
    return Agent(
        name="image_transcriber",
        model=IMAGE_TRANSCRIBE_MODEL,
        description=(
            "Transcribes an attached diagram image into an exhaustive "
            "component/edge/group inventory for the diagram generator."
        ),
        instruction=TRANSCRIBE_INSTRUCTION,
        generate_content_config=GenerateContentConfig(temperature=0),
    )
