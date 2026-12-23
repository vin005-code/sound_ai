import json, math
from PIL import Image, ImageDraw, ImageFont
F = ImageFont.load_default(size=20)
meta = []
def save(name, title, keys, desc, draw):
    im = Image.new("RGB", (600, 340), "white"); d = ImageDraw.Draw(im)
    d.text((20, 15), title, "black", F); draw(d); im.save(f"images/{name}.png")
    meta.append({"id": f"img_{len(meta)+1:03}", "filename": f"{name}.png", "title": title, "keywords": keys, "description": desc})
def t(d, x, y, s): d.text((x, y), s, "black", F)
def bell(d):
    d.pieslice((220, 90, 380, 290), 180, 360, outline="black", width=4); d.line((200, 190, 400, 190), "black", 5)
    for r in (110, 140, 170):
        for a in (-30, 150): d.arc((300-r, 180-r, 300+r, 180+r), a, a+60, "blue", 3)
    t(d, 150, 290, "Struck bell vibrates and makes sound")
def fork(d):
    d.line((260, 70, 260, 200, 340, 200, 340, 70), "black", 10); d.line((300, 200, 300, 290), "black", 10)
    for x in (225, 205, 375, 395): d.arc((x-15, 80, x+15, 160), 100 if x < 300 else 280, 260 if x < 300 else 80, "blue", 3)
    t(d, 190, 305, "Prongs move to and fro")
def medium(d):
    for x in range(40, 560, 8):
        x2 = x + 14*math.sin(x/28)
        for y in range(100, 230, 20): d.ellipse((x2, y, x2+4, y+4), "navy")
    t(d, 40, 260, "Compressions and rarefactions travel through air"); t(d, 40, 295, "No medium (vacuum) means no sound")
def ear(d):
    for i, s in enumerate(["Outer ear", "Ear canal", "Eardrum", "Three bones", "Cochlea"]):
        x = 10 + i*118; d.rectangle((x, 140, x+108, 200), outline="black", width=2); t(d, x+5, 160, s)
        if i: d.line((x-10, 170, x, 170), "blue", 4)
    t(d, 60, 260, "Then the auditory nerve carries signals to the brain")
def waves(d):
    for y, amp, k, s in [(100, 35, 40, "Large amplitude: loud"), (190, 12, 40, "Small amplitude: soft"), (280, 25, 12, "High frequency: high pitch")]:
        d.line([(x, y+amp*math.sin(x/k)) for x in range(20, 320)], "blue", 3); t(d, 340, y-12, s)
save("bell", "Bell Vibration", ["bell", "vibrat"], "A struck bell vibrates to produce sound", bell)
save("tuning_fork", "Tuning Fork", ["tuning fork", "prong"], "Vibrating prongs of a tuning fork", fork)
save("medium", "Sound Needs a Medium", ["medium", "vacuum", "compression", "rarefaction", "propagat"], "How sound travels through a medium", medium)
save("ear", "How We Hear", ["ear", "eardrum", "cochlea", "hearing"], "Path of sound through the human ear", ear)
save("waves", "Loudness and Pitch", ["amplitude", "frequency", "loud", "pitch"], "Amplitude changes loudness, frequency changes pitch", waves)
json.dump(meta, open("images.json", "w"), indent=2)
