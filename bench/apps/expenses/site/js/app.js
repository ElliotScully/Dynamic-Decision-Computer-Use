const STORAGE_KEY = "transactions";

// DOM Elements
const form = document.querySelector("#transaction-form");
const descriptionInput = document.querySelector("#description");
const amountInput = document.querySelector("#amount");
const typeSelect = document.querySelector("#type");
const filterSelect = document.querySelector("#filter");
const list = document.querySelector("#transaction-list");
const balanceE1 = document.querySelector("#balance");
const incomeE1 = document.querySelector("#income");
const expenseE1 = document.querySelector("#expense");

// State and Storage Functions

function loadTransactions() {
    try {
        return JSON.parse(localStorage.getItem(STORAGE_KEY)) ?? [];
    }   catch {
        return [];
    }
}

function saveTransactions() {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(transactions));
}

let transactions = loadTransactions();

// Core logic
function calculateTotals(items) {
    const income = items
        .filter((t) => t.type === "income")
        .reduce((sum, t) => sum + t.amount, 0);

    const expense = items
        .filter((t) => t.type === "expense")
        .reduce((sum, t) => sum + t.amount, 0);

    return { income, expense, balance: income - expense };
}

function formatMoney(value) {
    return new Intl.NumberFormat(undefined, {
        style: "currency",
        currency: "USD",
    }).format(value);
}

// Render the UI
function render() {
    const filter = filterSelect.value;
    const visible = 
        filter === "all" ? transactions : transactions.filter((t) => t.type === filter);

        list.innerHTML = "";
        visible.forEach((t) => {
            const li = document.createElement("li");
            li.classList.add(t.type);
            li.dataset.id = t.id;

            const text = document.createElement("span");
            text.textContent = `${t.description}: ${formatMoney(t.amount)}`;

            const btn = document.createElement("button");
            btn.textContent = "Delete";
            btn.classList.add("delete-btn");

            li.append(text, btn);
            list.append(li);
        });

        const totals = calculateTotals(transactions);
        balanceE1.textContent = formatMoney(totals.balance);
        incomeE1.textContent = formatMoney(totals.income);
        expenseE1.textContent = formatMoney(totals.expense);
}

// Events
form.addEventListener("submit", (e) => {
    e.preventDefault();

    const description = descriptionInput.value.trim();
    const amount = parseFloat(amountInput.value);
    if (!description || Number.isNaN(amount) || amount <= 0) return;

    transactions.push({
        id: Date.now(),
        description,
        amount,
        type: typeSelect.value,
        date: new Date().toISOString(),
    });

    saveTransactions();
    render();
    form.reset();
});

// Event delegation: one listener handles every delete button
list.addEventListener("click", (e) => {
    if (!e.target.classList.contains("delete-btn")) return;
    const id = Number(e.target.closest("li").dataset.id);
    transactions = transactions.filter((t) => t.id !== id);
    saveTransactions();
    render();
});

filterSelect.addEventListener("change", render);

render(); // Initial draw on page load