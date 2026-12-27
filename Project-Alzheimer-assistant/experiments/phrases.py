"""Labelled English requests for measuring item pickers.

Written by hand on 2026-12-20, before any model was run on them, so no picker
was tuned to them. They are not from real users: a person with Alzheimer's will
phrase things in ways not imagined here, and real speech-to-text output will
have its own errors. Treat scores on this set as a first comparison, not as
real-world accuracy.

Each entry: (sentence, answer, kind). ``answer`` is an item label or ``None``
when the right response is not to pick an item (an untracked thing, small
talk, or no search at all). ``kind``:

* ``direct``   -- names the item or a common synonym
* ``indirect`` -- describes a need, not the item ("I can't read the paper")
* ``misheard`` -- a plausible speech-to-text error
* ``none``     -- no tracked item is wanted

Only sentences with one clear answer are included. "I'm going out" could mean
keys or wallet, and the right response there is to ask, which this set does
not try to score.
"""

PHRASES = [
    # --- glasses ---------------------------------------------------------
    ("where are my glasses", "glasses", "direct"),
    ("I can't find my glasses anywhere", "glasses", "direct"),
    ("have you seen my specs", "glasses", "direct"),
    ("where did I put my reading glasses", "glasses", "direct"),
    ("I lost my spectacles again", "glasses", "direct"),
    ("help me find my eyeglasses please", "glasses", "direct"),
    ("I can't read the newspaper, where are my reading things", "glasses", "indirect"),
    ("everything looks blurry, I need the things for my eyes", "glasses", "indirect"),
    ("I want to read my book but I can't see the words", "glasses", "indirect"),
    ("where are the things I wear on my nose", "glasses", "indirect"),
    ("I need my lenses with the frames", "glasses", "indirect"),
    ("the letters are too small, where is my eyewear", "glasses", "indirect"),
    ("where are my glossies", "glasses", "misheard"),
    ("I can't find my classes", "glasses", "misheard"),
    ("where are my glases", "glasses", "misheard"),
    ("where did I leave my specks", "glasses", "misheard"),
    # --- keys --------------------------------------------------------------
    ("where are my keys", "keys", "direct"),
    ("I can't find the house keys", "keys", "direct"),
    ("have you seen my keyring", "keys", "direct"),
    ("where did I put my door keys", "keys", "direct"),
    ("I lost my key", "keys", "direct"),
    ("help me find my car keys", "keys", "direct"),
    ("I need to lock the front door but I can't find the thing to lock it", "keys", "indirect"),
    ("how do I open the door, where is the thing for the lock", "keys", "indirect"),
    ("I can't get into the shed, where did I put the bunch with the metal tag", "keys", "indirect"),
    ("where is the ring with all the little metal things for the doors", "keys", "indirect"),
    ("I want to start the car but I need the thing for the ignition", "keys", "indirect"),
    ("where are my keyes", "keys", "misheard"),
    ("I can't find my kiss", "keys", "misheard"),
    ("where did I put the keez", "keys", "misheard"),
    # --- phone -----------------------------------------------------------
    ("where is my phone", "phone", "direct"),
    ("I can't find my mobile", "phone", "direct"),
    ("have you seen my cell phone", "phone", "direct"),
    ("where did I put my smartphone", "phone", "direct"),
    ("help me find the telephone", "phone", "direct"),
    ("I lost my iphone", "phone", "direct"),
    ("I want to call my daughter but I don't know where the thing I call with is", "phone", "indirect"),
    ("where is the thing I send messages with", "phone", "indirect"),
    ("I need to ring my son, where did I leave it", "phone", "indirect"),
    ("where's the little screen I talk to my family on", "phone", "indirect"),
    ("I want to look at the photos of my grandchildren on my device", "phone", "indirect"),
    ("where is my fone", "phone", "misheard"),
    ("I can't find my foam", "phone", "misheard"),
    ("where did I put my mobil", "phone", "misheard"),
    # --- remote ----------------------------------------------------------
    ("where is the remote", "remote", "direct"),
    ("I can't find the TV remote", "remote", "direct"),
    ("have you seen the remote control", "remote", "direct"),
    ("where did I put the clicker", "remote", "direct"),
    ("help me find the television remote", "remote", "direct"),
    ("I want to change the channel, where is the thing for the TV", "remote", "indirect"),
    ("the television is too loud and I can't find the thing to turn it down", "remote", "indirect"),
    ("how do I switch on the telly, where is the little box with buttons", "remote", "indirect"),
    ("I want to watch the news, where's the thing with the buttons", "remote", "indirect"),
    ("where is the zapper", "remote", "indirect"),
    ("where is the remoat", "remote", "misheard"),
    ("I can't find the re mote", "remote", "misheard"),
    ("where did I put the remote controller", "remote", "direct"),
    # --- wallet ----------------------------------------------------------
    ("where is my wallet", "wallet", "direct"),
    ("I can't find my purse", "wallet", "direct"),
    ("have you seen my billfold", "wallet", "direct"),
    ("where did I put my wallet", "wallet", "direct"),
    ("help me find my purse please", "wallet", "direct"),
    ("I need to pay the delivery man, where is my money", "wallet", "indirect"),
    ("where did I put my cards and cash", "wallet", "indirect"),
    ("I want to go shopping but I can't find the thing with my bank card", "wallet", "indirect"),
    ("where is the leather thing I keep my money in", "wallet", "indirect"),
    ("I need my ID card, where's the thing I keep it in", "wallet", "indirect"),
    ("where is my wallit", "wallet", "misheard"),
    ("I can't find my walled", "wallet", "misheard"),
    ("where did I put my pers", "wallet", "misheard"),
    # --- no tracked item -------------------------------------------------
    ("where is my umbrella", None, "none"),
    ("I can't find my coat", None, "none"),
    ("have you seen my handbag", None, "none"),
    ("where are my shoes", None, "none"),
    ("where did I put my book", None, "none"),
    ("I lost my hat", None, "none"),
    ("where is my cup of tea", None, "none"),
    ("where is the dog", None, "none"),
    ("where is my walking stick", None, "none"),
    ("I can't find my pills", None, "none"),
    ("where are my slippers", None, "none"),
    ("where is the newspaper", None, "none"),
    ("where is my glass of water", None, "none"),
    ("what time is it", None, "none"),
    ("what day is it today", None, "none"),
    ("hello", None, "none"),
    ("thank you", None, "none"),
    ("I'm feeling tired", None, "none"),
    ("is it going to rain today", None, "none"),
    ("turn on the light please", None, "none"),
    ("who are you", None, "none"),
    ("I found my glasses, thanks", None, "none"),
    ("never mind, I have my keys", None, "none"),
    ("my daughter will phone me later", None, "none"),
    ("the remote is on the table, don't worry", None, "none"),
    ("can you play some music", None, "none"),
    ("I'm hungry", None, "none"),
    ("where is the bathroom", None, "none"),
    ("when is my doctor's appointment", None, "none"),
    ("good morning", None, "none"),
]

LABELS = ("glasses", "keys", "phone", "remote", "wallet")


def split(phrases=PHRASES):
    """Alternate entries into a tuning half and a scoring half, balanced by kind and answer."""
    tune, score = [], []
    groups: dict = {}
    for entry in phrases:
        groups.setdefault((entry[1], entry[2]), []).append(entry)
    for entries in groups.values():
        for index, entry in enumerate(entries):
            (tune if index % 2 == 0 else score).append(entry)
    return tune, score
