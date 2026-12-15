import math


def get_duration(prompt ="Duration (seconds): " ):
   while True:
     try:
        d = float(input(prompt))
        if not math.isfinite(d) or d <= 0:
         print("type a finite positive number\n")
         continue
        return d
     except ValueError:
       print("Please enter a number\n")
       continue
       
       