import os
import io
import torch
import numpy as np
from flask import Flask, request, jsonify, send_from_directory, render_template, session
from flask_cors import CORS
from pymongo import MongoClient
from bson.objectid import ObjectId
import faiss
from werkzeug.utils import secure_filename
import time
import uuid
from ai_model import (
    get_multimodal_embedding,
    get_text_embedding,
    get_image_embedding,
    FoundItemDatabase
)

# --- 1. AI Model and Database Initialization ---
# Note: The AI model classes and functions are now imported directly from 'ai_model.py'
# You should ensure your ai_model.py file contains the necessary code.

app = Flask(__name__)
CORS(app)  # Enable CORS for front-end access

# Session configuration
app.secret_key = 'your-secret-key-change-this-in-production'
app.config['SESSION_COOKIE_SECURE'] = False  # Set to True in production with HTTPS
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'

# Configuration for file uploads
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# MongoDB client setup
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("DB_NAME", "lost_and_found")

# UPDATED: Set similarity threshold as a constant
SIMILARITY_THRESHOLD = 80.0

try:
    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]
    found_items_collection = db.found_items
    lost_items_collection = db.lost_items
    matches_collection = db.potential_matches
    print("Successfully connected to MongoDB.")
except Exception as e:
    print(f"Error connecting to MongoDB: {e}")
    client = None

# Initialize and populate the FAISS indexes on startup
found_db = FoundItemDatabase()
lost_db = FoundItemDatabase()  # Reusing the same class for lost items

if client:
    # Populate found items index
    all_found_items = list(found_items_collection.find({}))
    if all_found_items:
        print(f"Populating FAISS index with {len(all_found_items)} found items...")
        for item in all_found_items:
            if 'embedding' in item and isinstance(item['embedding'], list):
                found_db.add_item(item['embedding'], item['_id'])
            else:
                print(f"Warning: Found item {item.get('_id')} has no valid embedding. Skipping.")
        print("Found items FAISS index populated.")
    else:
        print("No found items in the database. Starting with an empty index.")
    
    # Populate lost items index
    all_lost_items = list(lost_items_collection.find({}))
    if all_lost_items:
        print(f"Populating FAISS index with {len(all_lost_items)} lost items...")
        for item in all_lost_items:
            if 'embedding' in item and isinstance(item['embedding'], list):
                lost_db.add_item(item['embedding'], item['_id'])
            else:
                print(f"Warning: Lost item {item.get('_id')} has no valid embedding. Skipping.")
        print("Lost items FAISS index populated.")
    else:
        print("No lost items in the database. Starting with an empty index.")

def get_or_create_user_session():
    """Get or create a user session ID."""
    if 'user_id' not in session:
        session['user_id'] = str(uuid.uuid4())
        session['user_name'] = f"User_{session['user_id'][:8]}"
    return session['user_id']

def get_full_item_details(item_ids_with_similarity, collection):
    """Retrieves full item details from MongoDB based on a list of IDs."""
    match_details = []
    for item_id, similarity in item_ids_with_similarity:
        if isinstance(item_id, ObjectId):
            item = collection.find_one({"_id": item_id})
            if item:
                del item['embedding']
                item['_id'] = str(item['_id'])
                # Convert numpy.float32 to a standard Python float
                item['similarity'] = float(round(similarity, 2)) 
                match_details.append(item)
    return match_details

def create_potential_match(lost_item_id, found_item_id, similarity, found_item_details):
    """Create a potential match record in the database."""
    try:
        match_doc = {
            "lost_item_id": lost_item_id,
            "found_item_id": found_item_id,
            "similarity": similarity,
            "found_item_name": found_item_details.get('name', ''),
            "found_item_description": found_item_details.get('description', ''),
            "found_item_location": found_item_details.get('location', ''),
            "found_item_contact": found_item_details.get('contact', ''),
            "found_item_image_url": found_item_details.get('image_url', ''),
            "status": "pending",  # pending, claimed, expired
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp": time.time()
        }
        matches_collection.insert_one(match_doc)
        print(f"Created potential match: Lost {lost_item_id} <-> Found {found_item_id} ({similarity}%)")
    except Exception as e:
        print(f"Error creating potential match: {e}")

def refresh_all_matches():
    """Refresh all potential matches by comparing all lost items with all found items."""
    if client is None:
        return {"error": "Database connection failed", "matches_created": 0}
    
    try:
        # Clear existing matches to avoid duplicates
        matches_collection.delete_many({})
        print("Cleared existing matches.")
        
        # Get all lost items
        all_lost_items = list(lost_items_collection.find({}))
        all_found_items = list(found_items_collection.find({}))
        
        if not all_lost_items or not all_found_items:
            return {"message": "No items to match", "matches_created": 0}
        
        print(f"Refreshing matches: {len(all_lost_items)} lost items vs {len(all_found_items)} found items")
        
        matches_created = 0
        
        # For each lost item, find matches with all found items
        for lost_item in all_lost_items:
            if 'embedding' not in lost_item or not isinstance(lost_item['embedding'], list):
                print(f"Warning: Lost item {lost_item.get('_id')} has no valid embedding. Skipping.")
                continue
                
            lost_embedding = lost_item['embedding']
            lost_item_id = lost_item['_id']
            
            # Search for similar found items
            matches = found_db.search_similar(lost_embedding)
            filtered_matches = [(item_id, similarity) for item_id, similarity in matches if similarity >= SIMILARITY_THRESHOLD]
            
            # Create potential matches
            for found_item_id, similarity in filtered_matches:
                # Get found item details
                found_item = found_items_collection.find_one({"_id": found_item_id})
                if found_item:
                    create_potential_match(lost_item_id, found_item_id, similarity, found_item)
                    matches_created += 1
        
        print(f"Match refresh completed. Created {matches_created} new matches.")
        return {"message": f"Match refresh completed", "matches_created": matches_created}
        
    except Exception as e:
        print(f"Error refreshing matches: {e}")
        return {"error": f"Failed to refresh matches: {str(e)}", "matches_created": 0}

def get_match_statistics():
    """Get statistics about matches for the dashboard."""
    if client is None:
        return {"total_matches": 0, "high_confidence_matches": 0, "recent_matches": 0}
    
    try:
        # Get total matches
        total_matches = matches_collection.count_documents({"status": "pending"})
        
        # Get high confidence matches (90%+ similarity)
        high_confidence_matches = matches_collection.count_documents({
            "status": "pending",
            "similarity": {"$gte": 90.0}
        })
        
        # Get recent matches (last 24 hours)
        recent_time = time.time() - (24 * 60 * 60)
        recent_matches = matches_collection.count_documents({
            "status": "pending",
            "timestamp": {"$gte": recent_time}
        })
        
        return {
            "total_matches": total_matches,
            "high_confidence_matches": high_confidence_matches,
            "recent_matches": recent_matches
        }
    except Exception as e:
        print(f"Error getting match statistics: {e}")
        return {"total_matches": 0, "high_confidence_matches": 0, "recent_matches": 0}

# --- 2. API Endpoints ---

@app.route('/found_item', methods=['POST'])
def add_found_item():
    """API endpoint to add a new found item to the system."""
    if client is None:
        return jsonify({"error": "Database connection failed"}), 500

    text = request.form.get('description', '')
    item_name = request.form.get('item-name', '')
    location = request.form.get('location', '')
    contact = request.form.get('contact', '')
    image_file = request.files.get('file-upload')
    
    image_path = None
    if image_file and image_file.filename:
        filename = secure_filename(f"{int(time.time())}_{image_file.filename}")
        image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        image_file.save(image_path)

    image_bytes = None
    if image_path:
        with open(image_path, 'rb') as img:
            image_bytes = img.read()
            
    embedding = get_multimodal_embedding(f"{item_name} {text}", image_bytes)
    
    if embedding is None or not np.any(embedding):
        return jsonify({"error": "Failed to generate embedding for the item."}), 400

    item_doc = {
        "name": item_name,
        "description": text,
        "location": location,
        "contact": contact,
        "embedding": embedding,
        "image_url": f"{UPLOAD_FOLDER}/{filename}" if image_path else None,
        "type": "found",
        "timestamp": time.time()
    }

    result = found_items_collection.insert_one(item_doc)
    
    found_db.add_item(embedding, result.inserted_id)
    
    # Search for matching lost items with 80% threshold
    matches = lost_db.search_similar(embedding)
    filtered_matches = [(item_id, similarity) for item_id, similarity in matches if similarity >= SIMILARITY_THRESHOLD]
    
    # Create potential matches for each found match
    match_count = 0
    for lost_item_id, similarity in filtered_matches:
        create_potential_match(lost_item_id, result.inserted_id, similarity, item_doc)
        match_count += 1
    
    message = f"Found item added successfully!"
    if match_count > 0:
        message += f" Found {match_count} potential match(es) with lost items!"
    
    return jsonify({
        "message": message, 
        "item_id": str(result.inserted_id),
        "matches_found": match_count
    }), 201

@app.route('/lost_item/search', methods=['POST'])
def search_lost_item():
    """API endpoint to search for a lost item and find matches."""
    if client is None:
        return jsonify({"error": "Database connection failed"}), 500

    text = request.form.get('description', '')
    item_name = request.form.get('item-name', '')
    image_file = request.files.get('file-upload')
    
    image_bytes = None
    if image_file and image_file.filename:
        image_bytes = image_file.read()
    
    lost_embedding = get_multimodal_embedding(f"{item_name} {text}", image_bytes)
    
    if lost_embedding is None or not np.any(lost_embedding):
        return jsonify({"error": "Failed to generate a query embedding."}), 400

    matches = found_db.search_similar(lost_embedding)
    
    # Filter matches to only include items with 80% or higher similarity
    filtered_matches = [(item_id, similarity) for item_id, similarity in matches if similarity >= SIMILARITY_THRESHOLD]
    
    match_details = get_full_item_details(filtered_matches, found_items_collection)

    return jsonify({"matches": match_details}), 200

@app.route('/lost_item', methods=['POST'])
def add_lost_item():
    """API endpoint to add a new lost item to the system."""
    if client is None:
        return jsonify({"error": "Database connection failed"}), 500

    # Get or create user session
    user_id = get_or_create_user_session()

    # Get form data with validation
    text = request.form.get('description', '').strip()
    item_name = request.form.get('item-name', '').strip()
    location = request.form.get('location', '').strip()
    contact = request.form.get('contact', '').strip()
    image_file = request.files.get('file-upload')
    
    # Validate required fields
    if not item_name:
        return jsonify({"error": "Item name is required"}), 400
    if not text:
        return jsonify({"error": "Description is required"}), 400
    if not location:
        return jsonify({"error": "Location is required"}), 400
    if not contact:
        return jsonify({"error": "Contact information is required"}), 400
    
    # Handle image upload
    image_path = None
    filename = None
    if image_file and image_file.filename:
        filename = secure_filename(f"{int(time.time())}_{image_file.filename}")
        image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        image_file.save(image_path)

    # Process image for embedding
    image_bytes = None
    if image_path:
        with open(image_path, 'rb') as img:
            image_bytes = img.read()
            
    # Generate embedding
    embedding = get_multimodal_embedding(f"{item_name} {text}", image_bytes)
    
    if embedding is None or not np.any(embedding):
        return jsonify({"error": "Failed to generate embedding for the item."}), 400

    # Create document with all required fields including user tracking
    item_doc = {
        "name": item_name,
        "description": text,
        "location": location,
        "contact": contact,
        "embedding": embedding,
        "image_url": f"{UPLOAD_FOLDER}/{filename}" if image_path else None,
        "type": "lost",
        "user_id": user_id,
        "timestamp": time.time(),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    try:
        # Insert into lost_items collection
        lost_items_collection = db.lost_items
        result = lost_items_collection.insert_one(item_doc)
        
        print(f"Successfully inserted lost item: {item_name} with ID: {result.inserted_id} for user: {user_id}")
        
        # Add to lost items FAISS index
        lost_db.add_item(embedding, result.inserted_id)
        
        # Search for matches immediately after insertion with 80% threshold
        matches = found_db.search_similar(embedding)
        filtered_matches = [(item_id, similarity) for item_id, similarity in matches if similarity >= SIMILARITY_THRESHOLD]
        match_details = get_full_item_details(filtered_matches, found_items_collection)
        
        # UPDATED: Create potential matches in the database for qualifying found items
        for found_item_id, similarity in filtered_matches:
            # Get the found item details for creating the match record
            found_item = found_items_collection.find_one({"_id": found_item_id})
            if found_item:
                create_potential_match(str(result.inserted_id), found_item_id, similarity, found_item)
        
        return jsonify({
            "message": "Lost item reported successfully! We'll notify you if a match is found.", 
            "item_id": str(result.inserted_id),
            "item_name": item_name,
            "matches": match_details,
            "match_count": len(match_details)
        }), 201
        
    except Exception as e:
        print(f"Error inserting lost item: {e}")
        return jsonify({"error": "Failed to save lost item to database"}), 500

@app.route('/api/refresh_matches', methods=['POST'])
def refresh_matches():
    """API endpoint to manually refresh all potential matches."""
    result = refresh_all_matches()
    
    if "error" in result:
        return jsonify(result), 500
    else:
        return jsonify(result), 200

@app.route('/api/dashboard', methods=['GET'])
def get_dashboard_data():
    """UPDATED: API endpoint to get dashboard data: user's lost items, found items, and potential matches."""
    if client is None:
        return jsonify({"error": "Database connection failed"}), 500
    
    try:
        # Get user session
        user_id = get_or_create_user_session()
        
        # Get user's lost items
        user_lost_items = list(lost_items_collection.find({"user_id": user_id}).sort("timestamp", -1))
        user_lost_item_ids = [str(item['_id']) for item in user_lost_items]
        
        # Get potential matches for user's lost items with 80%+ similarity threshold
        matches = list(matches_collection.find({
            "lost_item_id": {"$in": user_lost_item_ids},
            "similarity": {"$gte": SIMILARITY_THRESHOLD},  # Only matches with 80%+ similarity
            "status": "pending"
        }).sort("similarity", -1))  # Sort by similarity (highest first)
        
        # Get found items that are NOT matched to any lost item (unmatched found items)
        matched_found_item_ids = [match['found_item_id'] for match in matches]
        unmatched_found_items = list(found_items_collection.find({
            "_id": {"$nin": matched_found_item_ids}
        }).sort("timestamp", -1))
        
        # Get match statistics
        stats = get_match_statistics()
        
        # Format lost items for display
        formatted_lost_items = []
        for item in user_lost_items:
            formatted_item = {
                "_id": str(item['_id']),
                "name": item.get('name', ''),
                "description": item.get('description', ''),
                "location": item.get('location', ''),
                "contact": item.get('contact', ''),
                "image_url": item.get('image_url', ''),
                "type": "lost",
                "created_at": item.get('created_at', ''),
                "timestamp": item.get('timestamp', 0)
            }
            formatted_lost_items.append(formatted_item)
        
        # Format potential matches for display (only 80%+ matches)
        formatted_matches = []
        for match in matches:
            # Double-check similarity threshold (extra safety)
            if match['similarity'] >= SIMILARITY_THRESHOLD:
                formatted_match = {
                    "_id": str(match['_id']),
                    "name": match['found_item_name'],
                    "description": match['found_item_description'],
                    "location": match['found_item_location'],
                    "contact": match['found_item_contact'],
                    "image_url": match['found_item_image_url'],
                    "similarity": match['similarity'],
                    "type": "found",
                    "match_type": "potential_match",  # Indicates this is a potential match
                    "created_at": match['created_at'],
                    "timestamp": match['timestamp'],
                    "match_id": str(match['_id']),
                    "found_item_id": str(match['found_item_id']),
                    "lost_item_id": str(match['lost_item_id'])
                }
                formatted_matches.append(formatted_match)
        
        # Format unmatched found items for display
        formatted_found_items = []
        for item in unmatched_found_items:
            formatted_item = {
                "_id": str(item['_id']),
                "name": item.get('name', ''),
                "description": item.get('description', ''),
                "location": item.get('location', ''),
                "contact": item.get('contact', ''),
                "image_url": item.get('image_url', ''),
                "type": "found",
                "match_type": "unmatched",  # Indicates this is an unmatched found item
                "created_at": item.get('created_at', ''),
                "timestamp": item.get('timestamp', 0)
            }
            formatted_found_items.append(formatted_item)
        
        # Combine all items: lost items, potential matches, and unmatched found items
        all_items = formatted_lost_items + formatted_matches + formatted_found_items
        
        return jsonify({
            "items": all_items, 
            "lost_count": len(formatted_lost_items),
            "matches_count": len(formatted_matches),
            "found_count": len(formatted_found_items),
            "total_count": len(all_items),
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "statistics": stats
        }), 200
        
    except Exception as e:
        print(f"Error retrieving dashboard data: {e}")
        return jsonify({"error": "Failed to retrieve dashboard data"}), 500

@app.route('/api/lost_items', methods=['GET'])
def get_lost_items():
    """API endpoint to get a list of lost items for the current user."""
    if client is None:
        return jsonify({"error": "Database connection failed"}), 500
    
    try:
        # Get user session
        user_id = get_or_create_user_session()
        
        lost_items_collection = db.lost_items
        # Only get items for the current user
        items = list(lost_items_collection.find({"user_id": user_id}).sort("timestamp", -1))
        
        for item in items:
            item['_id'] = str(item['_id'])
            # Remove embedding for API response (it's large)
            if 'embedding' in item:
                del item['embedding']
        
        return jsonify({"items": items, "count": len(items), "user_id": user_id}), 200
        
    except Exception as e:
        print(f"Error retrieving lost items: {e}")
        return jsonify({"error": "Failed to retrieve lost items"}), 500

@app.route('/api/user_info', methods=['GET'])
def get_user_info():
    """API endpoint to get current user session information."""
    user_id = get_or_create_user_session()
    return jsonify({
        "user_id": user_id,
        "user_name": session.get('user_name', f"User_{user_id[:8]}")
    }), 200

@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    """API endpoint to serve uploaded image files."""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# --- NEW: Serve the index.html file directly from the Flask app ---
@app.route('/')
def serve_frontend():
    """Renders the main frontend page."""
    return render_template('index.html')

if __name__ == '__main__':
    app.run(host='0.0.0.0', debug=True, port=5000)