import streamlit as st
from supabase import create_client
import cv2
import pytesseract
import pandas as pd
import re
from PIL import Image
import numpy as np

# Page Config
st.set_page_config(page_title="AI Receipt Line-Item Parser", layout="wide")

# CSS fonting
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Montserrat', sans-serif !important;
    }
    </style>
""", unsafe_allow_html=True)

st.title("Receipt Item Parser🧾")
st.write("Upload a receipt to automatically split and categorize individual purchases.")

if "expenses" not in st.session_state:
    st.session_state.expenses = pd.DataFrame(columns=["Item Name", "Category", "Price"])
if "auth_user" not in st.session_state:
    st.session_state.auth_user = None
if "access_token" not in st.session_state:
    st.session_state.access_token = None
if "refresh_token" not in st.session_state:
    st.session_state.refresh_token = None

#SUPABASE CONNECTION 
@st.cache_resource
def get_supabase():
    client = create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_KEY"],
    )
    if st.session_state.access_token and st.session_state.refresh_token:
        try:
            client.auth.set_session(
                st.session_state.access_token,
                st.session_state.refresh_token,
            )
        except Exception:
            st.session_state.auth_user = None
            st.session_state.access_token = None
            st.session_state.refresh_token = None
    return client

def sign_up_user(email: str, password: str):
    res = get_supabase().auth.sign_up({"email": email, "password": password})
    return res


def sign_in_user(email: str, password: str):
    res = get_supabase().auth.sign_in_with_password({"email": email, "password": password})
    if res.session:
        st.session_state.access_token = res.session.access_token
        st.session_state.refresh_token = res.session.refresh_token
    st.session_state.auth_user = res.user


def sign_out_user():
    try:
        get_supabase().auth.sign_out()
    except Exception:
        pass
    st.session_state.auth_user = None
    st.session_state.access_token = None
    st.session_state.refresh_token = None
    
def delete_current_account():
    user = st.session_state.auth_user
    if not user:
        raise ValueError("No signed-in user to delete.")

    admin_client = create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_SERVICE_ROLE_KEY"],
    )
    admin_client.auth.admin.delete_user(user.id)
    sign_out_user()


def add_expense(item: str, cost: float, expense_type: str):
    if not st.session_state.auth_user:
        raise ValueError("You must be signed in to save expenses.")
    get_supabase().table("expenses").insert({
        "item": item,
        "cost": cost,
        "expense_type": expense_type,
        "user_id": st.session_state.auth_user.id,
    }).execute()


def get_expenses():
    res = (
        get_supabase()
        .table("expenses")
        .select("id, item, cost, expense_type, created_at")
        .order("created_at", desc=True)
        .execute()
    )
    return res.data


def delete_expense(expense_ids):
    if isinstance(expense_ids, int):
        expense_ids = [expense_ids]
    if expense_ids:
        get_supabase().table("expenses").delete().in_("id", expense_ids).execute()
        
if not st.session_state.auth_user:
    st.subheader("Sign In or Create an Account")
    tab_login, tab_signup = st.tabs(["Sign In", "Sign Up"])

    with tab_login:
        with st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            login_submitted = st.form_submit_button("Sign In")
            if login_submitted:
                try:
                    sign_in_user(email.strip(), password)
                    st.rerun()
                except Exception as e:
                    st.error(f"Sign in failed: {e}")

    with tab_signup:
        with st.form("signup_form"):
            new_email = st.text_input("Email", key="signup_email")
            new_password = st.text_input("Password (min 6 chars)", type="password", key="signup_password")
            signup_submitted = st.form_submit_button("Create Account")
            if signup_submitted:
                try:
                    res = sign_up_user(new_email.strip(), new_password)
                    if res.session:
                        st.session_state.access_token = res.session.access_token
                        st.session_state.refresh_token = res.session.refresh_token
                        st.session_state.auth_user = res.user
                        st.rerun()
                    else:
                        st.success("Account created! Check your email to confirm before signing in. Then sign in again to continue.")
                except Exception as e:
                    st.error(f"Sign up failed: {e}")

    st.stop()

# Once signed in, show who is logged in and a Log Out button
top_bar_left, top_bar_right = st.columns([4, 1])
with top_bar_left:
    st.caption(f"Signed in as: {st.session_state.auth_user.email}")
with top_bar_right:
    if st.button("Log Out"):
        sign_out_user()
        st.rerun()
    
with st.popover("Account"):
    st.caption(f"Signed in as {st.session_state.auth_user.email}")
    if st.button("Log Out", use_container_width=True):
        sign_out_user()
        st.rerun()

    st.divider()
    confirm_delete = st.checkbox("I want to permanently delete my account and all saved expenses")
    if st.button("Delete Account", type="primary", disabled=not confirm_delete, use_container_width=True):
        try:
            delete_current_account()
            st.rerun()
        except Exception as e:
            st.error(f"Could not delete account: {e}")
# Image Preprocessing 
def preprocess_image(image):
    open_cv_image = np.array(image.convert('RGB'))
    open_cv_image = open_cv_image[:, :, ::-1].copy()
    gray = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (0, 0), fx=2, fy=2)
    _, thresh = cv2.threshold(resized, 140, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return thresh

# Line Item Parser
def parse_line_items(text):
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    
    # Try to extract merchant name from first non-empty line
    itemized_list = []
    
    #  words to ignore
    skip_keywords = ["expires", "total", "visa", "charge", "rec#", "vcd#", "thank", "come", "discount", "cash", "balance", "debit", "card", "%"]
    
    for line in lines:
        line_lower = line.lower()
        if any(skip in line_lower for skip in skip_keywords):
            continue
            
        # Look for a price pattern 
        price_match = re.search(r'(-?\d+\.\d{2})', line)
        
        if price_match:
            price_str = price_match.group(1)
            price = float(price_str)
            
            # Clean up item name
            item_name = line.replace(price_str, "").strip()
            item_name = re.sub(r'\s+[NF]\s*$', '', item_name).strip()
            item_name = re.sub(r'^\d+\s+', '', item_name).strip()
            
            if len(item_name) < 2:
                continue
                
            # Keyword based categorization
            item_lower = item_name.lower()
            if any(k in item_lower for k in ["tv", "led", "bluetooth", "electronic", "phone", "gadget", "device", "mobile", "smart-phone", "headphones", "earphones", "airpods", "earpods", "watch", "smart"]):
                category = "Electronics"
            elif any(k in item_lower for k in ["shampoo", "conditioner", "health", "beauty", "soap", "cream", "pharmacy", "face", "medicine", "cream", "tablets"]):
                category = "Health & Self-Care"
            elif any(k in item_lower for k in ["food", "grocery", "milk", "eggs", "bread", "cafe", "tea", "coffee", "snack", "water", "lunch", "dinner", "breakfast", "brunch", "biscuits", "chocolates", "fruits", "vegetables"]):
                category = "Food & Groceries"
            elif any(k in item_lower for k in ["shirt", "pants", "shoes", "cloth", "wear", "jeans", "socks", "t-shirt", "trousers", "chain", "bracelet", "necklace", "sandals", "skirt", "frock", "crop", "top", "denim", "clip"]):
                category = "Shopping"
            elif any(k in item_lower for k in ["tax", "taxes", "GST", "CGST", "SGST"]):
                category = "tax"
            else:
                category = "General Expense"
                
            itemized_list.append({
                "Item Name": item_name,
                "Category": category,
                "Price": price
            })
            
    # If OCR returns nothing valid, the dashboard provides a blank row so the user can type themselves manually
    if not itemized_list:
        st.write("We are having issues identifying the purchase. Mind filling it up manually?")
        itemized_list.append({
            "Item Name": "",
            "Category": "General Expense",
            "Price": 0.0
        })
        
    return itemized_list

# File uploader UI
uploaded_file = st.file_uploader("Upload Receipt Image (PNG, JPG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Uploaded Receipt")
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
    with col2:
        st.subheader("Extracted Line Items & Verification")
        with st.spinner("Parsing items using OCR..."):
            processed_img = preprocess_image(image)
            extracted_text = pytesseract.image_to_string(processed_img)
            
            parsed_items = parse_line_items(extracted_text)
            
            with st.form("confirm_form"):
                st.write("Review, edit, or add items below before submitting:")
                
                temp_df = pd.DataFrame(parsed_items)
                # num_rows="dynamic" lets you click '+' to add rows manually if OCR misses something
                edited_df = st.data_editor(temp_df, use_container_width=True, num_rows="dynamic", hide_index=True)
                
                submit_button = st.form_submit_button("Add Items to Dashboard")
                
                if submit_button:
                    st.session_state.expenses = pd.concat([st.session_state.expenses, edited_df], ignore_index=True)
                    st.success("Items successfully added and categorized!")
                    
                    # save items to database 
                    try:
                        for _, row in edited_df.iterrows():
                            item_val = str(row.get("Item Name", "")).strip()
                            cat_val = str(row.get("Category", "General Expense")).strip()
                            price_val = float(row.get("Price", 0.0))
                            if item_val:
                                add_expense(item_val, price_val, cat_val)
                        st.markdown('<p style="color:#ffffff;font-weight:600;">Saved items to database.</p>', unsafe_allow_html=True)
                    except Exception as e:
                        st.markdown(f'<p style="color:#ffffff;font-weight:600;">Database save error: {e}</p>', unsafe_allow_html=True)

    with st.expander("View Raw OCR Text"):
        st.text(extracted_text)

# Dashboard Section
st.markdown("---")
st.header("📊 Purchase Analytics")

if not st.session_state.expenses.empty:
    m1, m2 = st.columns(2)
    total_spent = st.session_state.expenses["Price"].sum()
    total_items = len(st.session_state.expenses)
    
    m1.metric("Total Tracked Spending", f"${total_spent:,.2f}")
    m2.metric("Total Items Logged", total_items)
    
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.subheader("Spending by Category")
        category_sum = st.session_state.expenses.groupby("Category")["Price"].sum()
        st.bar_chart(category_sum)
        
    with col_chart2:
        st.subheader("All Logged Line Items")
        st.dataframe(st.session_state.expenses, use_container_width=True)
else:
    st.info("No items processed yet. Upload a receipt above to populate your itemized dashboard!")
   
# making sure database is persistant     
st.markdown("---")
st.markdown('<h3 style="color:#107AB0;">Saved Expenses </h3>', unsafe_allow_html=True)
try:
    db_rows = get_expenses()
    if db_rows:
        db_df = pd.DataFrame(db_rows).drop(columns=["id"], errors="ignore")
        st.dataframe(db_df, use_container_width=True, hide_index=True)

        # Let user pick a row to delete
        options = {
            f"{row['item']} : ${row['cost']} ({row['expense_type']})": row["id"]
            for row in db_rows
        }
        selected_labels = st.multiselect("Select item(s) to delete:", list(options.keys()))

        if st.button("Delete Selected Expenses", disabled=not selected_labels):
            selected_ids = [options[label] for label in selected_labels]
            delete_expense(selected_ids)
            st.rerun()
    else:
        st.markdown('<p style="color:#107AB0;">No rows saved in database yet.</p>', unsafe_allow_html=True)
except Exception as e:
    st.markdown(f'<p style="color:#107AB0;">Could not load expenses from database: {e}</p>', unsafe_allow_html=True)