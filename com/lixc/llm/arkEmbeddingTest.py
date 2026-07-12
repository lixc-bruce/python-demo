import os
from volcenginesdkarkruntime import Ark
from dotenv import load_dotenv
load_dotenv()
client = Ark(
    api_key=os.getenv("ARK_API_KEY")
)

print("----- multimodal embeddings request -----")
resp = client.multimodal_embeddings.create(
    model="ep-20260624220308-q9kxd",
    input=[
        {
            "type":"text",
            "text":"天很蓝，海很深",
        },
        {
            "type":"image_url",
            "image_url":{
                "url": "https://ark-project.tos-cn-beijing.volces.com/images/view.jpeg"
            }
        }
    ]
)

print(resp)