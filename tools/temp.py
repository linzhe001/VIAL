
from transformers import AutoProcessor, AutoModelForImageTextToText

processor = AutoProcessor.from_pretrained("/root/VIAL/models/Qwen3-VL-2B-Thinking")
model = AutoModelForImageTextToText.from_pretrained("/root/VIAL/models/Qwen3-VL-2B-Thinking").to("cuda")
print(f"Model and processor loaded successfully on {model.device}")

for i in range(1000):

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "url": "https://th.bing.com/th/id/R.d2022dbefff1798158359ff638f6fee0?rik=a%2fQ%2fwkec4zYA8g&riu=http%3a%2f%2fi0.hdslb.com%2fbfs%2farchive%2f6855d9829070fbb0c6d49e83691bca58a82afe65.jpg&ehk=0E250CdODBBzqo8exi3nd1bwIYexbX1samO6oueVLtw%3d&risl=&pid=ImgRaw&r=0"},
                {"type": "text", "text": "describe this image"}
            ]
        },
    ]
    print("Messages prepared.")
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )
    inputs = inputs.to(model.device)

    print("Inputs processed.")
    generated_ids = model.generate(**inputs, max_new_tokens=2560)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    print("Output generated:")
    print(output_text)
'''["So, let's see. The user wants a description of the image. First, there are two chibi-style characters, which are cute and cartoonish. Both have horse-like features, like ears. Let's break down each element.\n\nFirst, the characters: two girls, probably from a game or anime. They have brown hair with a pink bow and a blue accessory on the side. Wait, no, the hair has a pink bow on top, and a blue ribbon? Wait, looking at the image: each has a pink bow (maybe a hair tie or bow), and a blue accessory, maybe a ribbon. Also, they have horse ears, so they're anthropomorphic horses. The hair is brown, with a light stripe on the side, and blue eyes.\n\nNow, their outfits: both wear similar dresses. The dress is white with purple accents—like a collar, a belt, and the skirt has a purple stripe. They also have white pants and shoes. The left character has a wink, and the right one has a more neutral expression? Wait, no: left is winking, right is smiling? Wait, let's check again. Left character: one eye wink, right eye open. Right character: both eyes open, smiling. Both have a small ponytail or ponytail? Wait, no, the hair is styled with a bow and a small accessory. Wait, the character on the left has a pink bow, and a blue ribbon (maybe), and the right one has the same but maybe different colors? Wait, no, the color scheme is consistent.\n\nBackground is plain white, so it's a simple illustration, no other elements. Let's check details: the left character has a small brown hair accessory (maybe a bow), and the right one has a blue bow? Wait, no, both have pink bows on top. Wait, the left character has a pink bow, and a blue ribbon (maybe), and the right one has a pink bow too. Wait, maybe the hair is brown with a light brown or white streak? Wait, the hair is brown, with a pink bow and a blue accessory on the side. Wait, maybe the blue is a ribbon. Let me count: each has a pink bow, a blue ribbon (maybe), and the rest. Also, they have white pants and shoes.\n\nSo, putting it all together:\n\nThe image features two chibi-style characters, both depicting anthropomorphic horses. They have brown hair styled with large pink bows and blue ribbons, and distinct horse ears. Both wear matching outfits consisting of white dresses with purple accents (collar, belt, skirt stripe), white pants, and small shoes. The left character winks with one eye, while the right character smiles with both eyes open. They stand against a plain white background, which emphasizes their colorful designs and cute features. The overall style is playful and cartoonish, typical of modern anime or game character designs.\n</think>\n\nThe image features two **chibi-style anthropomorphic horse characters** set against a plain white background, emphasizing their cute and vibrant design.  \n\n### Key Details:  \n- **Appearance**: Both characters have brown hair styled with large **pink bows** and **blue ribbons** (one on the side of the head, the other on top). They also have distinct **horse ears** (small, upright, and brown with lighter accents).  \n- **Expression & Pose**:  \n  - The character on the **left** winks with one eye, while the right character smiles broadly with both eyes open.  \n  - Both characters wear **matching outfits**: a white dress with purple accents (collar, belt, and skirt stripe), white pants, and small shoes.  \n- **Style & Composition**: The illustration is clean and minimalist, with no background distractions. The characters’ design leans into *kawaii* (cute) aesthetics, common in anime and game art, with bright colors and exaggerated features.  \n\nOverall, the image conveys a cheerful, playful tone through the characters’ expressive faces, coordinated outfits, and simple, uncluttered presentation."]
'''

'''
['So, let\'s look at the image. There are two cute chibi-style characters, probably from a game or animation, like "My Talking Animals" or similar. They\'re both girls with horse ears, so they\'re like horse-themed characters. \n\nFirst, the left character: she has brown hair with a pink bow on top, a blue ribbon, and a yellow hair clip. She\'s wearing a purple and white dress with a white apron, white socks, and brown shoes. Her expression is a wink, so she\'s smiling with one eye closed, the other open. \n\nThe right character: same hairstyle but different pose—she\'s pointing with one finger, maybe a "hello" or "hi" gesture. Her dress is similar, but the color scheme might differ slightly. Wait, the left one\'s dress has a purple top with white trim, and the right one too. Both have horse ears, so they\'re anthropomorphic horse characters.\n\nBoth characters have blue eyes, brown hair, pink and blue hair accessories. The background is plain white, so the focus is on the characters. They\'re designed with big eyes and small bodies, typical of chibi art. Let\'s check the details: hair is brown with a pink streak on the side, ponytail or braided? Wait, the left one has a pink bow, blue ribbon, and yellow clip. Right one has a pink bow too, maybe a different ribbon color.\n\nSo to describe: two chibi-style female characters with horse ears (brown and white), each wearing matching purple and white dresses with aprons, white socks, and brown shoes. Left character winks, right points. Hair accessories: pink bow (left), blue ribbon (both), yellow clips. Background white. Cute, friendly appearance, likely from a cute anime/manga style.\n</think>\n\nThe image features **two chibi-style characters** with anthropomorphic horse features, set against a plain white background. Both characters share a cohesive design aesthetic, with the following key elements:  \n\n### Visual Details:  \n- **Appearance**:  \n  - Each character has **brown hair** with a **pink bow** (left character) or **blue ribbon** (right character) adorned with a small yellow hair clip.  \n  - They have **horse ears** (brown with white tips) and **large, expressive blue eyes**, typical of chibi art style.  \n  - Their outfits consist of a **purple-and-white dress** with a white apron-style trim, paired with **white socks** and **brown shoes**.  \n\n- **Posture & Expression**:  \n  - *Left character*: Winking with one eye closed (a playful, friendly gesture), arms slightly bent (suggesting a casual pose).  \n  - *Right character*: Pointing upward with one finger (a "hello" or "hi" gesture), arms relaxed but expressive.  \n\n### Overall Style & Context:  \nThe art style is **cute and simplified**, emphasizing large eyes, small bodies, and bright colors—common in anime/manga-inspired chibi designs. The characters likely belong to a game, animated series, or fictional universe with a whimsical, lighthearted tone (e.g., *My Talking Animals*, *Sailor Moon*, or similar cute-themed media). The plain white background ensures full focus on the characters, highlighting their cheerful and endearing design.<|im_end|>'] (skip_special_tokens=False)
'''