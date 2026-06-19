import requests
import pandas as pd
import os

def fetch_bengaluru_tech_hubs():
    print("🌐 Connecting to OpenStreetMap Overpass API...")
    url = "https://overpass-api.de/api/interpreter"
    
    # Overpass QL Query: Targets corporate tech parks, IT campuses, and universities
    # inside a geographical bounding box wrapping metropolitan Bengaluru
    query = """
    [out:json][timeout:90];
    (
      node["office"="it_park"](12.80,77.45,13.15,77.80);
      way["office"="it_park"](12.80,77.45,13.15,77.80);
      node["building"="commercial"]["name"~"Tech|Park|Campus|Cessna|Eco",i](12.80,77.45,13.15,77.80);
      way["building"="commercial"]["name"~"Tech|Park|Campus|Cessna|Eco",i](12.80,77.45,13.15,77.80);
      node["amenity"="university"](12.80,77.45,13.15,77.80);
      way["amenity"="university"](12.80,77.45,13.15,77.80);
    );
    out center;
    """
    
    try:
        response = requests.post(url, data={'data': query})
        if response.status_code == 200:
            return response.json().get('elements', [])
        else:
            print(f"❌ Overpass API returned status code: {response.status_code}")
            return []
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        return []

def parse_and_save_data(elements):
    if not elements:
        print("⚠️ No elements to parse. Generating clean placeholder file for local pipeline stability...")
        return generate_fallback_data()

    parsed_hubs = []
    
    for item in elements:
        # Extract precise geographic coordinate points safely
        lat = item.get('lat') or item.get('center', {}).get('lat')
        lon = item.get('lon') or item.get('center', {}).get('lon')
        tags = item.get('tags', {})
        name = tags.get('name')
        
        # We only care about named infrastructural points
        if name and lat and lon:
            # Determine broad category type
            hub_type = "IT Park / Commercial"
            if tags.get('amenity') == 'university':
                hub_type = "University Campus"
                
            parsed_hubs.append({
                'hub_id': f"HUB_{item.get('id')}",
                'name': name,
                'latitude': lat,
                'longitude': lon,
                'hub_type': hub_type
            })
            
    df = pd.DataFrame(parsed_hubs)
    df = df.drop_duplicates(subset=['name']) # De-duplicate named polygons
    
    # Write cleanly into the raw data directory
    output_path = "data/raw/bengaluru_tech_hubs.csv"
    df.to_csv(output_path, index=False)
    print(f"\n💾 Success! Ingested {len(df)} major demand catalysts into '{output_path}'")
    return df

def generate_fallback_data():
    """Robust fallback: ensures development continues smoothly even if API times out."""
    fallback_data = [
        {"hub_id": "HUB_01", "name": "Manyata Tech Park", "latitude": 13.0451, "longitude": 77.6266, "hub_type": "IT Park / Commercial"},
        {"hub_id": "HUB_02", "name": "Prestige Tech Park (Marathahalli)", "latitude": 12.9365, "longitude": 77.6912, "hub_type": "IT Park / Commercial"},
        {"hub_id": "HUB_03", "name": "EcoSpace Business Park (Outer Ring Road)", "latitude": 12.9234, "longitude": 77.6804, "hub_type": "IT Park / Commercial"},
        {"hub_id": "HUB_04", "name": "Electronic City Phase 1 Campus", "latitude": 12.8562, "longitude": 77.6625, "hub_type": "IT Park / Commercial"},
        {"hub_id": "HUB_05", "name": "Bagmane Tech Park (CV Raman Nagar)", "latitude": 12.9794, "longitude": 77.6645, "hub_type": "IT Park / Commercial"},
        {"hub_id": "HUB_06", "name": "Christ University (Hosur Road)", "latitude": 12.9362, "longitude": 77.6057, "hub_type": "University Campus"},
        {"hub_id": "HUB_07", "name": "PES University (Hosakerehalli)", "latitude": 12.9344, "longitude": 77.5345, "hub_type": "University Campus"}
    ]
    df = pd.DataFrame(fallback_data)
    df.to_csv("data/raw/bengaluru_tech_hubs.csv", index=False)
    print("💾 Fallback file written successfully to 'data/raw/bengaluru_tech_hubs.csv'")
    return df

if __name__ == "__main__":
    raw_data = fetch_bengaluru_tech_hubs()
    df = parse_and_save_data(raw_data)
    print(df.head(5))