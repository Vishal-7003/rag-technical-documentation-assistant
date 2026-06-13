# Source: https://python.langchain.com/docs/concepts/lcel/

LangChain overview - Docs by LangChain
Documentation Index
Fetch the complete documentation index at:
/llms.txt
Use this file to discover all available pages before exploring further.
Skip to main content
Docs by LangChain
home page
Build
Search...
⌘
K
Search...
Navigation
LangChain overview
Overview
Deep Agents
LangChain
LangGraph
Integrations
Learn
Reference
Contribute
LangChain overview
Copy page
LangChain provides create_agent: a minimal, highly configurable agent harness. Compose exactly the agent your use case needs from model, tools, prompt, and middleware.
Copy page
Agent = Model + Harness.
LangChain provides
create_agent
: a minimal, highly configurable harness. The harness is everything around the model loop: the prompt, the tools, and any middleware that shapes behavior. Start with the primitives and compose exactly what your use case needs. Supports
OpenAI, Anthropic, Google, and more
.
LangChain vs. LangGraph vs. Deep Agents
Start with
Deep Agents
for a “batteries-included” agent with features like automatic context compression, a virtual filesystem, and subagent-spawning. Deep Agents are built on LangChain
agents
which you can also use directly.
Use
LangChain
(
create_agent
) for a highly customizable harness, easily tailored to your use case and data.
Use
LangGraph
, our low-level orchestration framework, for advanced needs combining deterministic and agentic workflows.
Use
LangSmith
to trace, debug, and evaluate agents built with any of these frameworks. Follow the
tracing quickstart
to get set up. We recommend you also set up
LangSmith Engine
which monitors your traces, detects issues, and proposes fixes.
​
Create an agent
This example demonstrates how to create a simple LangChain agent with a custom tool:
OpenAI
Google Gemini
Claude (Anthropic)
OpenRouter
Fireworks
Baseten
Ollama
Azure
AWS Bedrock
HuggingFace
# pip install -qU langchain "langchain[openai]"
from
langchain
.
agents
import
create_agent
def
get_weather
(
city
:
str
)
->
str
:
"""Get weather for a given city."""
return
f
"It's always sunny in
{
city
}
!"
agent
=
create_agent
(
model
=
"openai:gpt-5.4"
,
tools
=
[
get_weather
],
system_prompt
=
"You are a helpful assistant"
,
)
result
=
agent
.
invoke
(
{
"messages"
:
[{
"role"
:
"user"
,
"content"
:
"What's the weather in San Francisco?"
}]}
)
print
(
result
[
"
messages
"
][
-
1
].
content_blocks
)
See the
Installation instructions
and
Quickstart guide
to get started building your own agents and applications with LangChain.
Use
LangSmith
to trace requests, debug agent behavior, and evaluate outputs. Set
LANGSMITH_TRACING=true
and your API key to get started.
​
Core benefits
Standard model interface
Different providers have unique APIs for interacting with models, including the format of responses. LangChain standardizes how you interact with models so that you can seamlessly swap providers and avoid lock-in.
Learn more
Highly configurable harness
create_agent
is a minimal harness: model, tools, prompt, loop. Extend it with middleware: each piece handles one concern and composes freely. Build exactly the agent your use case needs, nothing more.
Learn more
Built on top of LangGraph
LangChain’s agents are built on top of LangGraph. This allows us to take advantage of LangGraph’s durable execution, human-in-the-loop support, persistence, and more.
Learn more
Debug with LangSmith
Gain deep visibility into complex agent behavior with visualization tools that trace execution paths, capture state transitions, and provide detailed runtime metrics.
Learn more
Connect these docs
to Claude, VSCode, and more via MCP for real-time answers.
Edit this page on GitHub
or
file an issue
.
Was this page helpful?
Yes
No
Install LangChain
Next
⌘
I