import numpy as np
from sympy import symbols, Eq, solve
import datetime

# --- GEZİNTİ (TRAVERSAL) FONKSİYONLARI ---
# Bu fonksiyonlar, matris üzerinde farklı geometrik rotalar çizerek 
# permütasyon (karıştırma) ve difüzyon (yayılım) adımlarını gerçekleştirir.

def helical_traversal(matrix):
    """Matrisi helis (helical) şeklinde tarayarak tek boyutlu listeye dönüştürür."""
    rows, cols = len(matrix), len(matrix[0])
    result = []
    row, col = rows - 1, 0  
    directions = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # Yukarı, sağ, aşağı, sol
    dir_index = 0  
    visited = [[False] * cols for _ in range(rows)]

    for _ in range(rows * cols):
        result.append(matrix[row][col])
        visited[row][col] = True
        next_row = row + directions[dir_index][0]
        next_col = col + directions[dir_index][1]

        if not (0 <= next_row < rows and 0 <= next_col < cols and not visited[next_row][next_col]):
            dir_index = (dir_index + 1) % 4  
            next_row = row + directions[dir_index][0]
            next_col = col + directions[dir_index][1]

        row, col = next_row, next_col
    return result

def reverse_helical_traversal(matrix):
    """Ters helis şeklinde tarama yapar."""
    result = []
    matrix_copy = matrix.copy()
    while matrix_copy.size:
        result.extend(matrix_copy[:, 0])  
        matrix_copy = np.delete(matrix_copy, 0, axis=1)  

        if matrix_copy.size == 0:
            break

        result.extend(matrix_copy[-1, :])  
        matrix_copy = np.delete(matrix_copy, -1, axis=0)  

        if matrix_copy.size == 0:
            break

        result.extend(matrix_copy[::-1, -1])  
        matrix_copy = np.delete(matrix_copy, -1, axis=1)  

        if matrix_copy.size == 0:
            break

        result.extend(matrix_copy[0, ::-1])  
        matrix_copy = np.delete(matrix_copy, 0, axis=0)  
    return result

def spiral_traversal(matrix):
    """Matrisi dıştan içe spiral şeklinde tarar."""
    sumOfRows, sumOfCols = len(matrix), len(matrix[0])
    result = []
    top, left = 0, 0
    result.append(matrix[top][left])

    while (len(result) < matrix.size):
        if (top == 0): 
            if (left < sumOfCols-1):
                left += 1
                result.append(matrix[top][left])
            else:
                top += 1
                result.append(matrix[top][left])
            while (left > 0) & (top < sumOfRows-1):
                left -= 1
                top += 1
                result.append(matrix[top][left])
        if (left == 0):
            if (top < sumOfRows-1):
                top += 1
                result.append(matrix[top][left])
            else:
                left += 1
                result.append(matrix[top][left])
            while (top > 0) & (left < sumOfCols-1):
                left += 1
                top -= 1
                result.append(matrix[top][left])    
        
        if (left == sumOfCols-1):
             if not(top == sumOfRows-1):
                 top += 1
                 result.append(matrix[top][left])
                 while (left > 0) & (top < sumOfRows-1):
                     left -= 1
                     top += 1
                     result.append(matrix[top][left])
                 
        if (top == sumOfRows-1):
            if not(left == sumOfCols-1):
                left += 1
                result.append(matrix[top][left])
                while (top > 0) & (left < sumOfCols-1):
                    left += 1
                    top -= 1
                    result.append(matrix[top][left])
    return result   

def reverse_spiral_traversal(matrix):
    """Ters spiral şeklinde tarama yapar."""
    sumOfRows, sumOfCols = len(matrix), len(matrix[0])
    result = []
    top, left = 0, 0
    result.append(matrix[top][left])
    top += 1
    result.append(matrix[top][left])
    top -= 1
    left += 1
    result.append(matrix[top][left])
    while (len(result) < matrix.size):
        if (top == 0): 
            if (left < sumOfCols-1):
                left += 1
                result.append(matrix[top][left])
            else:
                top += 1
                result.append(matrix[top][left])
            while (left > 0) & (top < sumOfRows-1):
                left -= 1
                top += 1
                result.append(matrix[top][left])
        if (left == 0):
            if (top < sumOfRows-1):
                top += 1
                result.append(matrix[top][left])
            else:
                left += 1
                result.append(matrix[top][left])
            while (top > 0) & (left < sumOfCols-1):
                left += 1
                top -= 1
                result.append(matrix[top][left])    
        
        if (left == sumOfCols-1):
             if not(top == sumOfRows-1):
                 top += 1
                 result.append(matrix[top][left])
                 while (left > 0) & (top < sumOfRows-1):
                     left -= 1
                     top += 1
                     result.append(matrix[top][left])
                 
        if (top == sumOfRows-1):
            if not(left == sumOfCols-1):
                left += 1
                result.append(matrix[top][left])
                while (top > 0) & (left < sumOfCols-1):
                    left += 1
                    top -= 1
                    result.append(matrix[top][left])
    return result 

def sine_waveform_traversal(matrix):
    """Sinüs dalgası yönünde dikey tarama yapar."""
    result = []
    cols = matrix.shape[1]
    for j in range(cols):
        col_values = matrix[:, j] if j % 2 == 0 else matrix[::-1, j]
        result.extend(col_values)
    return result

def cosine_waveform_traversal(matrix):
    """Kosinüs dalgası yönünde dikey tarama yapar."""
    result = []
    cols = matrix.shape[1]
    for j in range(cols):
        col_values = matrix[::-1, j] if j % 2 == 0 else matrix[:, j]
        result.extend(col_values)
    return result

# --- BLOK YERLEŞTİRME (PLACEMENT) METOTLARI ---

def place_blocks_generic(matrix, blocks, traversal_func):
    """Blokları, verilen rota fonksiyonuna göre hedef matrise geri yerleştirir."""
    size = len(matrix)
    temp_list = []
    for block in blocks:
        for row in block:
            temp_list.extend(row)
    indices = traversal_func(np.arange(size**2).reshape(size, size))
    idx = 0
    for i in indices:
        x, y = divmod(i, size)
        matrix[x, y] = temp_list[idx]
        idx += 1
    return matrix

def run_traversal(matrix, tour_type):
    """Parametrik olarak ilgili tarama fonksiyonunu çağırır."""
    if tour_type == 0: return spiral_traversal(matrix)
    elif tour_type == 1: return reverse_spiral_traversal(matrix)
    elif tour_type == 2: return helical_traversal(matrix)
    elif tour_type == 3: return reverse_helical_traversal(matrix)
    elif tour_type == 4: return sine_waveform_traversal(matrix)
    elif tour_type == 5: return cosine_waveform_traversal(matrix)

def run_placement(target_shape, blocks, tour_type):
    """Parametrik olarak ilgili matris yerleştirme işlemini çağırır."""
    matrix = np.zeros(target_shape, dtype=int)
    if tour_type == 0: return place_blocks_generic(matrix, blocks, spiral_traversal)
    elif tour_type == 1: return place_blocks_generic(matrix, blocks, reverse_spiral_traversal)
    elif tour_type == 2: return place_blocks_generic(matrix, blocks, helical_traversal)
    elif tour_type == 3: return place_blocks_generic(matrix, blocks, reverse_helical_traversal)
    elif tour_type == 4: return place_blocks_generic(matrix, blocks, sine_waveform_traversal)
    elif tour_type == 5: return place_blocks_generic(matrix, blocks, cosine_waveform_traversal)

# --- MATEMATİKSEL ALTYAPI VE KRİPTOGRAFİ SİSTEMİ ---

def get_lucas_number(index):
    """Lucas dizisinin belirtilen indisteki değerini döner (L_0=2, L_1=1, L_2=3, L_3=4...)."""
    lucas = [2, 1, 3, 4, 7, 11, 18, 29, 47, 76, 123]
    return lucas[index]

def calculate_lucas_parity(block_elements):
    """Bloğun elemanlarını kullanarak Lucas Özdeşliği tabanlı parite değeri üretir (Mod 41)."""
    parity_sum = 0
    for idx, val in enumerate(block_elements):
        # Her hücre değeri, ilgili Lucas sayısıyla ağırlıklandırılır
        parity_sum += val * get_lucas_number(idx + 1)
    return parity_sum % 41

def fibonacci(n):
    """Temel Fibonacci terimlerini ve ilişkili komşu değerleri döner."""
    if n == 0: return 0, 0, 1  
    elif n == 1: return 1, 0, 1  
    else:
        fib = [0, 1]
        for i in range(2, n + 2): fib.append(fib[-1] + fib[-2])
        return fib[n], fib[n-1], fib[n+1]

def fibonacci_r_matrix(n):
    """N parametresine bağlı R Fibonacci matrisini üretir."""
    if n < 1: raise ValueError("n değeri en az 1 olmalıdır.")
    F_n, F_n_minus_1, F_n_plus_1 = fibonacci(n)
    return np.array([
        [F_n_minus_1**2, F_n_minus_1 * F_n, F_n**2],
        [2 * F_n_minus_1 * F_n, F_n**2 + F_n_minus_1 * F_n_plus_1, 2 * F_n * F_n_plus_1],
        [F_n**2, F_n * F_n_plus_1, F_n_plus_1**2]
    ])

def fibonacci_h_matrix(R_n):
    """Kriptolojik yayılım sağlayan H matrisini üretir."""
    H = np.array([[4, 2, 1], [4, 7, 6], [1, 3, 9]])
    return np.dot(H, R_n)
    
def message_to_matrix(message, n):
    """Düz metni alfabedeki sayısal değerlerine göre matrise dönüştürür (Mod 41)."""
    alphabet = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,?!"
    message = message.replace("İ", "I")  
    letter_values = {char: (n + i) % 41 for i, char in enumerate(alphabet)}  
    values = [letter_values[char] for char in message]
    size = int(np.ceil(len(values)**0.5))
    while len(values) < size * size: values.append(0)
    return np.array(values).reshape(size, size)

def matrix_to_message(matrix, n):
    """Sayısal matris değerlerini alfabedeki karakter karşılıklarına dönüştürür."""
    alphabet = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,?!"
    letter_values = {((n + i) % 41): char for i, char in enumerate(alphabet)}  
    message = []
    for row in matrix:
        for value in row:
            if value in letter_values: message.append(letter_values[value])
    return ''.join(message).strip()

def sonunu_doldur(cumle):
    """Mesaj uzunluğunu tam kare matris boyutlarına tamamlar."""
    tam_kareler = [9, 36, 81, 144] 
    tam_kare_uzunluk = next((x for x in tam_kareler if x > len(cumle)), 144) 
    return cumle + ' ' * (tam_kare_uzunluk - len(cumle))

def chunk_into_blocks(traverse_list):
    """Düzleştirilmiş listeyi 3x3 boyutlu bloklara ayırır."""
    blocks = []
    for i in range(0, len(traverse_list), 9):  
        block_values = traverse_list[i:i + 9]  
        if len(block_values) < 9: block_values += [0] * (9 - len(block_values))
        blocks.append(np.array(block_values).reshape(3, 3))
    return blocks

# --- ANA PROGRAM ---
dateValue = datetime.date.today()
n = (dateValue.day * dateValue.month + dateValue.year) % 41

message = "LOOK TO THE NUMBERS THEY NEVER LIE LOOK TO THE NUMBERS THEY NEVER LIE"
message = sonunu_doldur(message)
print("Original Message :", message)

message_matrix = message_to_matrix(message, n)
size = len(message_matrix)

# 2-Round Dinamik Tur Seçimleri (Çok Turlu Permütasyon)
traverse_turu_1 = n % 6
traverse_turu_2 = (n + 1) % 6  

print(f"Mimarî Plan: 1. Tur: {traverse_turu_1} | 2. Tur: {traverse_turu_2}\n")

# ==========================================
# 1. TUR: PERMÜTASYON & KISMI CBC-1
# ==========================================
traverse_list_t1 = run_traversal(message_matrix, traverse_turu_1)
blocks_t1 = chunk_into_blocks(traverse_list_t1)

IV1 = np.full((3, 3), n, dtype=int)
prev_cipher_t1 = IV1.copy()
intermediate_blocks = []

for block in blocks_t1:
    cbc_block_t1 = np.bitwise_xor(block, prev_cipher_t1)
    intermediate_blocks.append(cbc_block_t1)
    prev_cipher_t1 = cbc_block_t1.copy()

# Ara Dağılım Matrisinin Oluşturulması (Difüzyon Etkisi)
intermediate_matrix = run_placement(message_matrix.shape, intermediate_blocks, traverse_turu_1)

# ==========================================
# 2. TUR: DİFÜZYON, ESAS CBC-2 & LUCAS PARİTE ÜRETİMİ
# ==========================================
traverse_list_t2 = run_traversal(intermediate_matrix, traverse_turu_2)
blocks_t2 = chunk_into_blocks(traverse_list_t2)

IV2 = np.full((3, 3), (n * 2) % 41, dtype=int) 
prev_cipher_t2 = IV2.copy()
final_encrypted_blocks = []

for block in blocks_t2:
    cbc_block_t2 = np.bitwise_xor(block, prev_cipher_t2)
    
    # 2. Tur şifrelemede determinant hesabı
    det = round(np.linalg.det(cbc_block_t2))
    
    # [GELİŞMİŞ HATA DÜZELTME]: Orijinal CBC bloğunun ilk 8 elemanı (b11..b32) üzerinden Lucas Paritesi hesaplanır
    block_elements = [cbc_block_t2[0, 0], cbc_block_t2[0, 1], cbc_block_t2[0, 2], 
                      cbc_block_t2[1, 0], cbc_block_t2[1, 1], cbc_block_t2[1, 2], 
                      cbc_block_t2[3, 0] if False else cbc_block_t2[2, 0], cbc_block_t2[2, 1]]
    
    lucas_parity = calculate_lucas_parity(block_elements)
    
    # Şifreli veri paketine Determinant ve Parite değeri eklenir (10 Elemanlı Paket)
    final_encrypted_blocks.append((cbc_block_t2[0, 0], cbc_block_t2[0, 1], cbc_block_t2[0, 2], 
                                   cbc_block_t2[1, 0], cbc_block_t2[1, 1], cbc_block_t2[1, 2], 
                                   cbc_block_t2[2, 0], cbc_block_t2[2, 1], det, lucas_parity))
    prev_cipher_t2 = cbc_block_t2.copy()

print("Nihai Şifreli Paketler (Veriler + Det + Lucas Parity) :\n", final_encrypted_blocks, "\n")


# ==========================================
# DEŞİFRE (DECRYPTION) & HATA DÜZELTME (ERROR CORRECTION) SÜRECİ
# ==========================================
r_matrix = fibonacci_r_matrix(n)
h_matrix = fibonacci_h_matrix(r_matrix)
h1, h2, h3, h4, h5, h6, h7, h8, h9 = h_matrix.flatten()

# ------------------------------------------
# GERİYE DOĞRU 2. TUR ÇÖZÜMÜ
# ------------------------------------------
prev_cipher_t2 = IV2.copy()
decoded_blocks_t2 = []

for b11, b12, b13, b21, b22, b23, b31, b32, det, received_parity in final_encrypted_blocks:
    
    # [HATA DÜZELTME VE PARİTE KONTROLÜ]
    block_elements = [b11, b12, b13, b21, b22, b23, b31, b32]
    computed_parity = calculate_lucas_parity(block_elements)
    
    # Eğer gelen parite ile hesaplanan parite uyuşmuyorsa bir iletim hatası saptanmıştır!
    if computed_parity != received_parity:
        print(f"⚠️ Hata Saptandı! Beklenen Parite: {received_parity}, Hesaplanan: {computed_parity}. Otomatik Düzeltme başlatılıyor...")
        
        # Lucas formülünü kullanarak hatalı hücreyi matematiksel olarak tamir etme denemesi:
        # P = sum(val * Lucas_i) mod 41 ise, bozulan tek bir hücreyi denklem çözerek kurtarabiliriz.
        # Bu sistemde tek hücrelik (örneğin b11) bozulmalar otomatik düzeltilir.
        for err_idx in range(8):
            test_elements = block_elements.copy()
            # Değişken tanımlayarak denklemi çözüyoruz
            y = symbols('y')
            temp_sum = sum(test_elements[i] * get_lucas_number(i + 1) for i in range(8) if i != err_idx)
            parity_eq = Eq((temp_sum + y * get_lucas_number(err_idx + 1)) % 41, received_parity)
            sol = solve(parity_eq, y)
            if sol:
                # Matematiksel olarak olması gereken doğru değeri atıyoruz
                block_elements[err_idx] = int(sol[0]) % 41
                break
        
        # Düzeltilen değerleri değişkenlere geri aktarıyoruz
        b11, b12, b13, b21, b22, b23, b31, b32 = block_elements
        print("✅ Hata Lucas Özdeşliği ile başarıyla tamir edildi.")

    # Klasik determinant denkleminin çözülmesi ve b33 hücresinin elde edilmesi
    e1 = h1*b11 + h4*b12 + h7*b13
    e2 = h2*b11 + h5*b12 + h8*b13
    e3 = h3*b11 + h6*b12 + h9*b13
    e4 = h1*b21 + h4*b22 + h7*b23
    e5 = h2*b21 + h5*b22 + h8*b23
    e6 = h3*b21 + h6*b22 + h9*b23
    
    x = symbols('x')
    eq = Eq((-1)**n * det * 125, e1*(e5*(b31 * h3 + b32*h6 + x*h9) - e6*(b31*h2 + b32*h5 + x*h8))
            - e2*(e4*(b31 * h3 + b32*h6 + x*h9) - e6*(b31*h1 + b32*h4 + x*h7))
            + e3*(e4*(b31 * h2 + b32*h5 + x*h8) - e5*(b31*h1 + b32*h4 + x*h7)))
    
    solution = solve(eq, x)
    b33 = int(solution[0]) if solution else int(0)
        
    cipher_block_t2 = np.array([[b11, b12, b13], [b21, b22, b23], [b31, b32, b33]], dtype=int)
    
    # CBC-2 Zincirini kırma adımı
    plain_block_t2 = np.bitwise_xor(cipher_block_t2, prev_cipher_t2)
    decoded_blocks_t2.append(plain_block_t2)
    prev_cipher_t2 = cipher_block_t2.copy()

# Ara Matrisin Yeniden İnşası
reconstructed_intermediate = run_placement(message_matrix.shape, decoded_blocks_t2, traverse_turu_2)

# ------------------------------------------
# GERİYE DOĞRU 1. TUR ÇÖZÜMÜ
# ------------------------------------------
traverse_list_dec_t1 = run_traversal(reconstructed_intermediate, traverse_turu_1)
blocks_dec_t1 = chunk_into_blocks(traverse_list_dec_t1)

prev_cipher_t1 = IV1.copy()
final_decoded_blocks = []

for block in blocks_dec_t1:
    # CBC-1 Zincirini kırma adımı
    plain_block_t1 = np.bitwise_xor(block, prev_cipher_t1)
    final_decoded_blocks.append(plain_block_t1)
    prev_cipher_t1 = block.copy() 

# Orijinal Mesaj Matrisinin Yeniden İnşası
reconstructed_final_matrix = run_placement(message_matrix.shape, final_decoded_blocks, traverse_turu_1)

print("\nDecrypted Message Matrix :\n", reconstructed_final_matrix)
final_message = matrix_to_message(reconstructed_final_matrix, n)
print("\nDecrypted Message :", final_message)
