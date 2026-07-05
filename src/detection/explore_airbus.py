"""
FAZA 2 (detekcija) — ovdje će doći U-Net.

Za FAZU 0 (upoznavanje podataka) vidi notebooks/00_explore_data.py.

TODO (kad kreneš na Fazu 2):
  - Dataset klasa koja vraća (slika, maska) parove
  - Binarni filter "ima/nema broda" da odbaciš prazne slike
  - U-Net model (encoder ResNet ili from-scratch)
  - Loss: kombinacija BCE + Dice
  - Metrike: IoU, F1
"""
