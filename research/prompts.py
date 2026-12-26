"""Prompt sets. AUDIT is only ever used for testing; TRAIN only for calibration text and fine-tuning."""
import itertools, os, sys
import importlib.util
_s = importlib.util.spec_from_file_location("p", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dingerbox", "prompts.py"))
_m = importlib.util.module_from_spec(_s); _s.loader.exec_module(_m)
MORE = """Describe the job of a lighthouse keeper.
How do I remove a coffee stain from a cotton shirt?
Write a Python function that checks whether a string is a palindrome.
Why do leaves change colour in autumn?
Give me five names for a small bakery.
Explain how a mortgage works to a first-time buyer.
Write a regular expression that matches an email address.
What are the main parts of a plant cell?
Summarise the plot of Romeo and Juliet in four sentences.
How can I sleep better at night?
Write a short speech for a friend's wedding.
What is the difference between RAM and a hard disk?
Plan a three-day trip to Pokhara on a small budget.
Explain the offside rule in football.
Write a CSS rule that centres a box on the page.
How do earthquakes happen?
Draft a complaint to a landlord about a broken heater.
What foods are high in iron?
Tell a short story about a lost umbrella.
How does a refrigerator keep food cold?
Write a Java class that represents a bank account.
What are the advantages of public transport?
Explain supply and demand with an example from a vegetable market.
How do I train a puppy to sit?
What is photosynthesis?
Write a product description for a wooden chair.
Compare tea and coffee in a short paragraph.
How do I calculate the area of a triangle?
Write a shell command that finds the ten largest files in a folder.
What is the role of the heart in the human body?
Give tips for speaking in front of a large audience.
Explain what an operating system does.
Who was Marie Curie?
Write a poem of four lines about winter.
How do I write a good summary of a research paper?
What is the difference between weather and climate?
Write a Python script that renames all files in a directory.
What should I check before renting a flat?
Explain how the moon causes tides.
Suggest three board games for a family evening.
How is paper recycled?
Write a thank-you note to a teacher.
What does a compiler do?
Describe the taste of a ripe mango.
How do I make a budget for one month?
What are the rules of chess for a beginner?
Explain why ships float.
Write a function that returns the largest number in a list.""".split("\n")
AUDIT = _m.DEFAULT + MORE
T = """volcanoes|the Roman Empire|bread baking|electric cars|bees|jazz music|glaciers|the printing press|yoga|coral reefs|bridges|honey|the Silk Road|black holes|gardening|cricket|dreams|robots|rice farming|the violin|deserts|satellites|cheese|mountain rescue|penguins|money|libraries|kites|the human eye|railways|spiders|pottery|wind power|maps|chocolate|swimming|clocks|forests|cameras|the stock market|soap|earth's atmosphere|bicycles|castles|databases|sorting algorithms|web servers|encryption|elephants|tea""".split("|")
F = ["Explain {} in simple terms.", "Write a short story that involves {}.", "List five interesting facts about {}.", "Write a letter to a friend about {}.",
     "What are common misunderstandings about {}?", "Write quiz questions with answers about {}.", "Give a brief history of {}.", "Write a short Python program related to {}."]
TRAIN = [f.format(t) for f, t in itertools.product(F, T)]
assert len(AUDIT) == len(set(AUDIT)) == 96 and len(TRAIN) == 400 and not set(AUDIT) & set(TRAIN)
