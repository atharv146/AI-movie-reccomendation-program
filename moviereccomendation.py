import os
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import customtkinter as ctk
from tkinter import filedialog, messagebox
from tkinter import ttk


folder_path = 'movies.csv'  
try:
    movies = pd.read_csv(os.path.join('movies.csv'))
except FileNotFoundError as e:
    raise Exception(f"Error loading dataset files: {e}")


movies['combined_features'] = movies['title'] + " " + movies['genres']


cv = CountVectorizer(stop_words='english')
count_matrix = cv.fit_transform(movies['combined_features'].fillna(""))
cosine_sim = cosine_similarity(count_matrix, count_matrix)


def recommend_movies_by_name(movie_name, num_recommendations=10, cosine_sim=cosine_sim, movies=movies):
    try:
        idx = movies[movies['title'].str.contains(movie_name, case=False, na=False)].index[0]
        sim_scores = list(enumerate(cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:num_recommendations + 1]  # Top N similar movies
        movie_indices = [i[0] for i in sim_scores]
        return movies.iloc[movie_indices][['title', 'genres']]
    except IndexError:
        return pd.DataFrame(columns=['title', 'genres'])


def save_recommendations(data):
    file_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV Files", "*.csv"), ("Text Files", "*.txt")])
    if file_path:
        if file_path.endswith(".csv"):
            data.to_csv(file_path, index=False)
        else:
            data.to_string(open(file_path, "w"))
        messagebox.showinfo("Save Successful", "Recommendations saved successfully.")


def load_recommendations():
    file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv"), ("Text Files", "*.txt")])
    if file_path:
        if file_path.endswith(".csv"):
            data = pd.read_csv(file_path)
        else:
            data = pd.read_csv(file_path, sep="\s{2,}", engine='python')
        show_loaded_recommendations(data)


def show_loaded_recommendations(data):
    for row in tree.get_children():
        tree.delete(row)
    for _, row in data.iterrows():
        tree.insert("", "end", values=(row['title'], row['genres']))


def reset_recommendations():
    for row in tree.get_children():
        tree.delete(row)


ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")
root = ctk.CTk()
root.title("Movie Recommendation System")
root.geometry("800x600")


input_frame = ctk.CTkFrame(root, corner_radius=10)
input_frame.pack(pady=20, padx=20, fill="x")

input_label = ctk.CTkLabel(input_frame, text="Enter Movie Name:")
input_label.pack(side="left", padx=10)

entry = ctk.CTkEntry(input_frame, width=400)
entry.pack(side="left", padx=10)

recommend_button = ctk.CTkButton(input_frame, text="Recommend", command=lambda: show_recommendations())
recommend_button.pack(side="left", padx=10)


num_label = ctk.CTkLabel(input_frame, text="Number of Recommendations:")
num_label.pack(side="left", padx=10)

num_entry = ctk.CTkEntry(input_frame, width=50)
num_entry.insert(0, "10")
num_entry.pack(side="left", padx=10)


def show_recommendations():
    movie_name = entry.get()
    try:
        num_recommendations = int(num_entry.get())
    except ValueError:
        messagebox.showwarning("Input Error", "Please enter a valid number for recommendations.")
        return

    if not movie_name:
        messagebox.showwarning("Input Error", "Please enter a movie name.")
        return

    recommendations = recommend_movies_by_name(movie_name, num_recommendations)
    if recommendations.empty:
        messagebox.showinfo("No Results", f"No recommendations found for '{movie_name}'.")
        return

 
    for row in tree.get_children():
        tree.delete(row)

 
    for _, row in recommendations.iterrows():
        tree.insert("", "end", values=(row['title'], row['genres']))


button_frame = ctk.CTkFrame(root, corner_radius=10)
button_frame.pack(pady=10, padx=20, fill="x")

save_button = ctk.CTkButton(button_frame, text="Save", command=lambda: save_recommendations(recommend_movies_by_name(entry.get(), int(num_entry.get()))))
save_button.pack(side="left", padx=10)

load_button = ctk.CTkButton(button_frame, text="Load", command=load_recommendations)
load_button.pack(side="left", padx=10)

reset_button = ctk.CTkButton(button_frame, text="Reset", command=reset_recommendations)
reset_button.pack(side="left", padx=10)

columns = ("Title", "Genres")
tree_frame = ctk.CTkFrame(root, corner_radius=10)
tree_frame.pack(pady=20, padx=20, fill="both", expand=True)

tree = ttk.Treeview(tree_frame, columns=columns, show="headings")
tree.pack(fill="both", expand=True)


for col in columns:
    tree.heading(col, text=col)
    tree.column(col, anchor="center")


root.mainloop()
