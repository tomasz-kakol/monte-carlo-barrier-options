# Redukcja wariancji w wyznaczaniu cen barierowych opcji kupna metodami Monte Carlo

## Projekt 1 - Wprowadzenie do symulacji i metod Monte Carlo, Instytut Matematyczny UWR
### Tomasz Kąkol

Repozytorium zawiera główne pliki wykorzystane do realizacji jednego z dwóch projektów z przedmiotu *Wprowadzenie do symulacji i metod Monte Carlo* prowadzonego na Instytucie Matematycznym UWR.

Zawartość repozytorium:

*report.pdf* - raport zawierający dokładne omówienie treści projektu, wykorzystanych metod oraz uzyskanych wyników.

*funkcje.py* - skrypt zawierający wszystkie funkcje wykorzystane do przeprowadzania symulacji Monte Carlo oraz wyznaczania wartości rozważanych opcji barierowych;

*generowanie_danych.py* - skrypt generujący dane wykorzystane we wszystkich sześciu tabelach oraz sześciu wykresach znajdujących się w raporcie.

*generowanie_wykresow.py* - skrypt generujący wszystkie sześć wykresów znajdujących się w raporcie.

*Project 1 Description.pdf* - plik PDF zawierający formalny opis zadań wymaganych do wykonania w projekcie.


#### Odtworzenie wyników:

W celu odtworzenia dokładnych wyników zawartych w tabelach oraz wykresach znajdujących się w raporcie należy uruchomić skrypt *generowanie_danych.py* (który wymaga obecności skryptu *funkcje.py*, ze względu na import metod). Po wykonaniu skryptu w folderze *data* utworzone zostaną pliki *tabelaX_dane.npy* (dla X = 1, 2, ..., 6) oraz *wykresX_dane* (dla X = 1, 2). W celu przekształcenia danych do wygenerowania wykresów znajdujących się w raporcie należy uruchomić skrypt *generowanie_wykresow.py*, który w oparciu o dane w folderze *data* wygeneruje pliki *wykresX.png* (dla X = 1, 2, 3).
