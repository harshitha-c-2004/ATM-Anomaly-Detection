import mysql.connector
from mysql.connector import Error

def create_database_and_tables():
    connection = None
    try:
        # Connect to MySQL server
        connection = mysql.connector.connect(
            host='localhost',
            user='root',
            password=''
        )
        
        if connection.is_connected():
            cursor = connection.cursor()
            
            # Drop database if exists
            cursor.execute("DROP DATABASE IF EXISTS atmanomaly_2025")
            print("Database dropped successfully")
            
            # Create database
            cursor.execute("CREATE DATABASE atmanomaly_2025")
            print("Database created successfully")
            
            # Use database
            cursor.execute("USE atmanomaly_2025")
            
            # Drop tables if exist
            cursor.execute("DROP TABLE IF EXISTS predictions")
            cursor.execute("DROP TABLE IF EXISTS users")
            print("Tables dropped successfully")
            
            # Create users table with shorter email field
            cursor.execute("""
                CREATE TABLE users (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    email VARCHAR(100) UNIQUE NOT NULL,
                    password VARCHAR(100) NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            print("Users table created successfully")
            
            # Create predictions table
            cursor.execute("""
                CREATE TABLE predictions (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    user_id INT NOT NULL,
                    video_name VARCHAR(100) NOT NULL,
                    result TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            print("Predictions table created successfully")
            
    except Error as e:
        print(f"Error while connecting to MySQL: {e}")
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()
            print("MySQL connection is closed")

if __name__ == "__main__":
    create_database_and_tables()