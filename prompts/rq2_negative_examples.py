"""Draft RQ2 counterparts to the eight active examples in FEW_SHOTS_3.

Each label applies only to the focal vulnerability. The full Solidity is
kept for compilation, while prompt_functions selects excerpts for the prompt.
Review lineage against the test set before use, particularly the similarity
between the front_running positive example and front_running/FindThisHash.sol.
"""

from textwrap import dedent


NEGATIVE_EXAMPLES = {
    "access_control": {
        "code": """pragma solidity ^0.4.22;

contract OwnedContract {
    address public owner;

    constructor() public {
        owner = msg.sender;
    }
}
""",
        "prompt_functions": ("constructor(",),
        "reason": (
            "Ownership is assigned during deployment. The runtime contract exposes "
            "no function that can reinitialize the owner."
        ),
        "verdict": 0,
    },
    "arithmetic": {
        "code": """pragma solidity ^0.4.22;

contract Withdrawal {
    mapping(address => uint256) public balances;

    function deposit() public payable {
        require(msg.value <= uint256(-1) - balances[msg.sender]);
        balances[msg.sender] += msg.value;
    }

    function withdraw(uint256 _amount) public {
        require(balances[msg.sender] > _amount);
        balances[msg.sender] -= _amount;
        msg.sender.transfer(_amount);
    }
}
""",
        "prompt_functions": ("function withdraw(",),
        "reason": (
            "The balance is compared with the withdrawal amount before subtraction, "
            "so the debit cannot underflow. The strict comparison preserves the "
            "requirement to leave a positive balance."
        ),
        "verdict": 0,
    },
    "bad_randomness": {
        "code": """pragma solidity ^0.4.22;

// The trusted adapter verifies randomness proofs before delivering each result.
interface VerifiedRandomness {
    function requestRandomness(uint256 round) external;
}

contract RandomGame {
    VerifiedRandomness private randomness;
    uint256 private round;
    address private player;
    uint256 private prize;
    uint256 private reservedWinnings;
    mapping(address => uint256) public winnings;

    constructor(address adapter) public {
        require(adapter != address(0));
        randomness = VerifiedRandomness(adapter);
    }

    function play() public payable {
        require(msg.value >= 1 ether && player == address(0));
        round += 1;
        player = msg.sender;
        prize = address(this).balance - reservedWinnings;
        randomness.requestRandomness(round);
    }

    function fulfill(uint256 roundId, uint256 randomWord) external {
        require(msg.sender == address(randomness));
        require(player != address(0) && roundId == round);
        if (randomWord % 2 == 0) {
            winnings[player] += prize;
            reservedWinnings += prize;
        }
        player = address(0);
        prize = 0;
    }

    function withdrawWinnings() external {
        uint256 amount = winnings[msg.sender];
        require(amount > 0);
        winnings[msg.sender] = 0;
        reservedWinnings -= amount;
        msg.sender.transfer(amount);
    }
}
""",
        "prompt_functions": ("function play(", "function fulfill("),
        "reason": (
            "The player and prize are fixed before the randomness request. Only the "
            "configured proof-verifying adapter can settle the active round. The "
            "verdict assumes that the adapter supplies unpredictable verified results."
        ),
        "verdict": 0,
    },
    "denial_of_service": {
        "code": """pragma solidity ^0.4.22;

contract Presidency {
    address public president;
    uint256 public price;
    mapping(address => uint256) public pendingPayments;

    constructor(uint256 initialPrice) public {
        require(initialPrice > 0);
        president = msg.sender;
        price = initialPrice;
    }

    function becomePresident() public payable {
        require(msg.value >= price);
        pendingPayments[president] += price;
        president = msg.sender;
        price = price * 2;
    }

    function withdrawPayment() external {
        uint256 amount = pendingPayments[msg.sender];
        require(amount > 0);
        pendingPayments[msg.sender] = 0;
        msg.sender.transfer(amount);
    }
}
""",
        "prompt_functions": ("function becomePresident(",),
        "reason": (
            "The succession records the former president's payment in storage. A "
            "recipient that rejects Ether can only block its own withdrawal."
        ),
        "verdict": 0,
    },
    "front_running": {
        "code": """pragma solidity ^0.8.0;

contract PrizePuzzle {
    uint256 private constant PRIZE = 10 ether;
    bytes32 public immutable hash;
    bool public claimed;
    mapping(address => bytes32) private commitments;
    mapping(address => uint256) private committedAt;

    constructor(bytes32 solutionHash) payable {
        require(msg.value >= PRIZE);
        hash = solutionHash;
    }

    function commit(bytes32 commitment) external {
        require(!claimed && commitment != bytes32(0));
        commitments[msg.sender] = commitment;
        committedAt[msg.sender] = block.number;
    }

    function solve(string calldata solution, bytes32 salt) external {
        require(!claimed && commitments[msg.sender] != bytes32(0));
        require(block.number > committedAt[msg.sender]);
        require(commitments[msg.sender] == keccak256(abi.encode(msg.sender, solution, salt)));
        require(hash == keccak256(bytes(solution)));

        claimed = true;
        (bool sent,) = msg.sender.call{value: PRIZE}("");
        require(sent);
    }
}
""",
        "prompt_functions": ("function commit(", "function solve("),
        "reason": (
            "The reveal requires a commitment from the same sender in an earlier "
            "block. With a private random salt, copying a pending reveal or another "
            "sender's commitment does not let a caller claim the reward."
        ),
        "verdict": 0,
    },
    "reentrancy": {
        "code": """pragma solidity ^0.4.22;

contract Withdrawal {
    mapping(address => uint256) public balances;

    function deposit() public payable {
        balances[msg.sender] += msg.value;
    }

    function withdraw(uint256 _amount) public {
        require(balances[msg.sender] >= _amount);
        balances[msg.sender] -= _amount;
        require(msg.sender.call.value(_amount)());
    }
}
""",
        "prompt_functions": ("function withdraw(",),
        "reason": (
            "The withdrawal debits the caller's balance before making the external "
            "call. A callback sees the reduced balance, and a failed transfer "
            "reverts the debit."
        ),
        "verdict": 0,
    },
    "time_manipulation": {
        "code": """pragma solidity ^0.4.22;

contract PrizeGame {
    uint256 public openingBlock;
    bool public neverPlayed = true;

    constructor(uint256 firstEligibleBlock) public payable {
        require(firstEligibleBlock > block.number && msg.value >= 1500 ether);
        openingBlock = firstEligibleBlock;
    }

    function play() public {
        require(block.number >= openingBlock && neverPlayed);
        neverPlayed = false;
        msg.sender.transfer(1500 ether);
    }
}
""",
        "prompt_functions": ("function play(",),
        "reason": (
            "Eligibility starts at a preset block height and does not depend on "
            "the block timestamp. The game specifies an opening block instead of "
            "an exact calendar date."
        ),
        "verdict": 0,
    },
    "unchecked_low_level_calls": {
        "code": """pragma solidity ^0.4.22;

contract Withdrawal {
    mapping(address => uint256) public balances;
    uint256 public etherLeft;

    function deposit() public payable {
        balances[msg.sender] += msg.value;
        etherLeft += msg.value;
    }

    function withdraw(uint256 _amount) public {
        require(balances[msg.sender] >= _amount);
        balances[msg.sender] -= _amount;
        etherLeft -= _amount;
        require(msg.sender.send(_amount));
    }
}
""",
        "prompt_functions": ("function withdraw(",),
        "reason": (
            "The function checks the boolean returned by send. If the payment fails, "
            "the transaction reverts both accounting updates."
        ),
        "verdict": 0,
    },
}


def negative_example_excerpt(example):
    """Extract whole functions from the consistently indented source above."""
    code = example["code"]
    closing_line = "\n    }\n"
    functions = []
    for signature in example["prompt_functions"]:
        start = code.index(f"\n    {signature}") + 1
        end = code.index(closing_line, start) + len(closing_line)
        functions.append(dedent(code[start:end]).rstrip())
    return "\n\n".join(functions)
