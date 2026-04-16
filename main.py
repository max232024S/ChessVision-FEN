import numpy as np
from transformation import solve_homography, order_board_corners

predictions = {
    "boxes": [
        {
            "id": "1",
            "label": "black_pawn",
            "x": "2082.04",
            "y": "1467.05",
            "width": "159.67",
            "height": "276.47",
            "confidence": 0.9966989755630493
        },
        {
            "id": "2",
            "label": "white_rook",
            "x": "4610.32",
            "y": "3148.85",
            "width": "364.67",
            "height": "448.34",
            "confidence": 0.9964847564697266
        },
        {
            "id": "3",
            "label": "black_pawn",
            "x": "1786.39",
            "y": "2766.75",
            "width": "226.44",
            "height": "319.52",
            "confidence": 0.9964057207107544
        },
        {
            "id": "4",
            "label": "black_pawn",
            "x": "2179.65",
            "y": "1289.24",
            "width": "148.52",
            "height": "262.87",
            "confidence": 0.9962749481201172
        },
        {
            "id": "5",
            "label": "black_rook",
            "x": "1890.98",
            "y": "1241.13",
            "width": "201.51",
            "height": "325.97",
            "confidence": 0.9960951209068298
        },
        {
            "id": "6",
            "label": "white_pawn",
            "x": "3667.62",
            "y": "1224.40",
            "width": "147.99",
            "height": "272.46",
            "confidence": 0.9959684610366821
        },
        {
            "id": "7",
            "label": "black_queen",
            "x": "1492.13",
            "y": "2077.44",
            "width": "323.63",
            "height": "501.59",
            "confidence": 1
        },
        {
            "id": "8",
            "label": "white_pawn",
            "x": "4060.88",
            "y": "3107.02",
            "width": "249.62",
            "height": "354.73",
            "confidence": 0.9956493973731995
        },
        {
            "id": "9",
            "label": "white_pawn",
            "x": "3536.53",
            "y": "2765.36",
            "width": "224.69",
            "height": "339.39",
            "confidence": 0.9954127669334412
        },
        {
            "id": "A",
            "label": "white_rook",
            "x": "3968.84",
            "y": "1202.09",
            "width": "199.94",
            "height": "306.10",
            "confidence": 0.9948898553848267
        },
        {
            "id": "B",
            "label": "black_pawn",
            "x": "1638.57",
            "y": "3093.07",
            "width": "240.38",
            "height": "321.27",
            "confidence": 0.9948115348815918
        },
        {
            "id": "C",
            "label": "white_bishop",
            "x": "4125.02",
            "y": "1529.80",
            "width": "218.94",
            "height": "439.63",
            "confidence": 0.9946944117546082
        },
        {
            "id": "D",
            "label": "black_rook",
            "x": "1147.70",
            "y": "3098.65",
            "width": "366.06",
            "height": "414.18",
            "confidence": 0.9945598244667053
        },
        {
            "id": "E",
            "label": "black_pawn",
            "x": "1856.12",
            "y": "2415.33",
            "width": "215.98",
            "height": "312.38",
            "confidence": 0.9944930076599121
        },
        {
            "id": "F",
            "label": "white_king",
            "x": "4275.63",
            "y": "1711.09",
            "width": "303.83",
            "height": "587.45",
            "confidence": 0.9943431615829468
        },
        {
            "id": "G",
            "label": "white_queen",
            "x": "4279.71",
            "y": "2025.18",
            "width": "314.12",
            "height": "543.36",
            "confidence": 1
        },
        {
            "id": "H",
            "label": "black_pawn",
            "x": "2709.57",
            "y": "2146.18",
            "width": "183.03",
            "height": "302.79",
            "confidence": 0.9930061101913452
        },
        {
            "id": "I",
            "label": "black_king",
            "x": "1599.19",
            "y": "1817.28",
            "width": "302.79",
            "height": "544.56",
            "confidence": 1
        },
        {
            "id": "J",
            "label": "black_knight",
            "x": "1831.02",
            "y": "1441.95",
            "width": "199.94",
            "height": "335.04",
            "confidence": 0.9925528764724731
        },
        {
            "id": "K",
            "label": "white_bishop",
            "x": "4010.67",
            "y": "2738.86",
            "width": "267.40",
            "height": "432.65",
            "confidence": 0.9922182559967041
        },
        {
            "id": "L",
            "label": "white_pawn",
            "x": "3795.91",
            "y": "1842.18",
            "width": "189.31",
            "height": "305.05",
            "confidence": 0.9921756982803345
        },
        {
            "id": "M",
            "label": "black_pawn",
            "x": "2016.49",
            "y": "1889.59",
            "width": "175.54",
            "height": "294.42",
            "confidence": 0.9918772578239441
        },
        {
            "id": "N",
            "label": "black_pawn",
            "x": "2061.12",
            "y": "1695.75",
            "width": "179.20",
            "height": "301.74",
            "confidence": 0.9913976192474365
        },
        {
            "id": "O",
            "label": "black_bishop",
            "x": "1708.30",
            "y": "1624.63",
            "width": "225.91",
            "height": "398.84",
            "confidence": 0.9911864995956421
        },
        {
            "id": "P",
            "label": "white_knight",
            "x": "4448.55",
            "y": "2681.68",
            "width": "284.31",
            "height": "462.29",
            "confidence": 0.9897834062576294
        },
        {
            "id": "Q",
            "label": "white_pawn",
            "x": "3968.84",
            "y": "2390.23",
            "width": "209.70",
            "height": "297.73",
            "confidence": 0.9891414642333984
        },
        {
            "id": "R",
            "label": "white_pawn",
            "x": "3868.43",
            "y": "2086.22",
            "width": "190.70",
            "height": "270.89",
            "confidence": 0.9876846075057983
        },
        {
            "id": "S",
            "label": "white_knight",
            "x": "4094.34",
            "y": "1411.27",
            "width": "201.51",
            "height": "342.53",
            "confidence": 0.987553596496582
        },
        {
            "id": "T",
            "label": "white_pawn",
            "x": "3734.55",
            "y": "1426.61",
            "width": "156.10",
            "height": "302.79",
            "confidence": 0.9874811768531799
        },
        {
            "id": "U",
            "label": "black_knight",
            "x": "1326.20",
            "y": "2741.65",
            "width": "335.73",
            "height": "459.85",
            "confidence": 0.9870808720588684
        },
        {
            "id": "V",
            "label": "black_bishop",
            "x": "1426.61",
            "y": "2420.91",
            "width": "300.52",
            "height": "414.18",
            "confidence": 0.9841353297233582
        },
        {
            "id": "X",
            "label": "white_pawn",
            "x": "3750.12",
            "y": "1596.33",
            "width": "177.17",
            "height": "256.27",
            "confidence": None
        },
        {
            "id": "Y",
            "type": "polygon",
            "label": "board_edges",
            "x": "2915.0000",
            "y": "2342.5000",
            "width": "3900.0000",
            "height": "2195.0000",
            "points": [
                [
                    965,
                    3425
                ],
                [
                    4865,
                    3440
                ],
                [
                    4155,
                    1245
                ],
                [
                    1770,
                    1305
                ]
            ]
        }
    ],
    "height": 4284,
    "key": "IMG_5862.jpg",
    "width": 5712
}

CLASS_TO_FEN = {
    "white_king":   "K",
    "white_queen":  "Q",
    "white_rook":   "R",
    "white_bishop": "B",
    "white_knight": "N",
    "white_pawn":   "P",
    "black_king":   "k",
    "black_queen":  "q",
    "black_rook":   "r",
    "black_bishop": "b",
    "black_knight": "n",
    "black_pawn":   "p",
}
num_rows = 8
num_cols = 8
grid = [["-"] * num_cols for _ in range(num_rows)]


# takes in data dictionary and returns np array of corners
# format [bottom_left, bottom_right, top_right, top_left]
def get_board_corners(data):
    # order: [bottom_left, bottom_right, top_right, top_left]
    for box in data["boxes"]:
        if box.get("label") == "board_edges" and "points" in box:
            corners = order_board_corners(box["points"])
            # extend the top edge outward by ~1 square height
            # the model's polygon clips the back rank, so piece centers overshoot
            top_right, top_left = corners[2], corners[3]
            bottom_right, bottom_left = corners[1], corners[0]
            row_height_right = (bottom_right - top_right) / 8
            row_height_left = (bottom_left - top_left) / 8
            corners[2] = top_right - row_height_right * 0.5
            corners[3] = top_left - row_height_left * 0.5
            return corners
    raise ValueError("No board_edges polygon found")



def locate_square(H_inv, x, y): # finds chess board square using inverse homography
    p = np.array([x, y, 1.0])
    q = H_inv @ p
    u, v = q[0] / q[2], q[1] / q[2]
    # clamp pieces that overshoot the edge by up to half a square
    if -0.5 <= u < 0: u = 0.0
    if 8.0 <= u <= 8.5: u = 7.99
    if -0.5 <= v < 0: v = 0.0
    if 8.0 <= v <= 8.5: v = 7.99
    col = int(u)
    row = int(v)
    if not (0 <= col < 8 and 0 <= row < 8):
        return None
    return row, col



# loop through predictions to fill in grid pieces
def fill_grid(grid):
  board_corners = get_board_corners(predictions)
  BOARD_PLANE = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], dtype=np.float64)
  H = solve_homography(BOARD_PLANE, board_corners)
  H_inv = np.linalg.inv(H)

  for piece in predictions['boxes']:
      label = piece.get('label', '')
      if label not in CLASS_TO_FEN:
          continue
      x, y = float(piece['x']), float(piece['y'])
      loc = locate_square(H_inv, x, y)
      if loc is None:
          print(f"  SKIPPED {label} at ({x}, {y}) - outside board") #little debug
          continue
      board_row, board_col = loc
      if grid[board_row][board_col] != "-":
          print(f"  COLLISION {label} overwrites {grid[board_row][board_col]} at row={board_row} col={board_col}")
      print(f"  {label} at ({x}, {y}) -> row={board_row} col={board_col}")
      grid[board_row][board_col] = CLASS_TO_FEN[label]
  return grid



"""Takes grid format and converts into FEN notation string
"""
def toFEN(grid):
   ranks = []
   for row in grid:
      rank = ""
      empty = 0
      for cell in row:
        if cell == "-":
          empty += 1
          
        else:
           if empty:
              rank += str(empty)
              empty = 0
           rank += cell
      if empty:
         rank += str(empty)
      
      ranks.append(rank)
   ranks = "/".join(ranks)
   return ranks
  
         
         
      
         
# temp execution
chess_board = fill_grid(grid)
# rotate 90° clockwise: black-left/white-right which is standard FEN orientation
chess_board = [list(row) for row in zip(*chess_board[::-1])]
print(toFEN(chess_board))







"""TENTATIVE PLAN:
1. create grid using border calculations and division by 8
2. iterate through grid and check if each"""

