import numpy as np
import pandas as pd

def get_distance_type(distance):
    if 0 <= distance < 5:
        return 'short'
    elif 5 <= distance < 10:
        return 'medium'
    elif 10 <= distance < 15:
        return 'long'
    elif 15 <= distance < 25:
        return 'very_long'
    elif distance >= 25:
        return 'after_midnight'


def haversine_distance(lat1, lon1, lat2, lon2):
    # Convert decimal degrees to radians
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    r = 6371  # Radius of earth in kilometers
    return r * c

def get_time_of_day(hour):
    if 6 <= hour < 12:
        return 'morning'
    elif 12 <= hour < 17:
        return 'afternoon'
    elif 17 <= hour < 20:
        return 'evening'
    elif 20 <= hour <24:
        return 'night'
    elif 0 <= hour < 6:
        return 'after_midnight'

def extract_datetime_features(ser):
    date_col = pd.to_datetime(ser,dayfirst=True)

    return (
        pd.DataFrame(
            {
                "day": date_col.dt.day,
                "month": date_col.dt.month,
                "year": date_col.dt.year,
                "day_of_week": date_col.dt.day_name(),
                "is_weekend": date_col.dt.day_name().isin(["Saturday","Sunday"]).astype(int)
            }
        ))

def data_cleaning(df):
    df = df.replace("NaN ",np.nan)
    df['Weatherconditions'] = df['Weatherconditions'].str.replace('conditions ', '').replace('NaN', np.nan)

    df = df.rename(columns={
        "Delivery_person_ID": 'rider_id',
        "Delivery_person_Age": "rider_age",
        "Delivery_person_Ratings": "rider_rating",
        "Restaurant_latitude": "hotel_lat",
        "Restaurant_longitude": "hotel_long",
        "Delivery_location_latitude": "delivery_lat",
        "Delivery_location_longitude": "delivery_long",
        "Order_Date": "order_date",
        "Time_Orderd": "order_time",
        "Time_Order_picked": "pickup_time",
        "Weatherconditions": "weather",
        "Road_traffic_density": "traffic",
        "Vehicle_condition": "vehicle_cond",
        "Type_of_order": "order_type",
        "Type_of_vehicle": "vehicle_type",
        "multiple_deliveries": "deliveries",
        "Festival": "festival",
        "City": "city_type",
        "Time_taken(min)": "time_taken"
    })

    # Column not required
    df.drop(columns=['ID'], inplace=True)

    # Get city code from rider_id
    df['city'] = df['rider_id'].str.split('RES').str.get(0)

    # Remove minors data
    df['rider_age'] = pd.to_numeric(df['rider_age'], errors='coerce')
    df = df[df['rider_age'] > 18]

    df['rider_rating'] = df['rider_rating'].astype(float)

    # Rider rating 6 is invalid
    df = df[df['rider_rating'] < 6]

    # set the lower bound limits for the lat and long
    lower_bound_lat = 6.44
    lower_bound_long = 68.70
    df = df[
        (df['hotel_lat'] >= lower_bound_lat) &
        (df['hotel_long'] >= lower_bound_long) &
        (df['delivery_lat'] >= lower_bound_lat) &
        (df['delivery_long'] >= lower_bound_long)
    ]

    # Handling date and time features
    df = pd.concat([df, extract_datetime_features(df['order_date'])], axis=1)
    df.drop(columns=['order_date', 'year', 'day_of_week'], inplace=True)

    # Classify time of day
    order_time_hr = pd.to_datetime(df['order_time'],format='mixed').dt.hour
    df['time_of_day'] = order_time_hr.apply(get_time_of_day)

    df['traffic'] = df['traffic'].str.rstrip().str.lower()
    df['order_type'] = df['order_type'].str.rstrip().str.lower()
    df['vehicle_type'] = df['vehicle_type'].str.rstrip()
    df['deliveries'] = df['deliveries'].astype(float)
    df['festival'] = df['festival'].str.lower().str.rstrip()
    df['city_type'] = df['city_type'].str.lower().str.rstrip()
    df['time_taken'] = df['time_taken'].str.replace("(min) ", "").astype(int)

    # Calculate haversine distance
    df['haversine_distance'] = haversine_distance(
        df['hotel_lat'], df['hotel_long'], df['delivery_lat'], df['delivery_long']
    )

    df['distance_type'] = df['haversine_distance'].apply(get_distance_type)

    return df